"""Item 1224: the spacer-prefix decode runs its sites in processes and gives the same files.

The expected values come from scipy, from brute-force distances and from the
one-process run, never from the code path under test.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pytest
from scipy import ndimage

from spacr import ops_prefix as P
from spacr import ops_sbs as S
from tests.test_ops_autotune_942 import DIRECT_CALL_FALLBACKS
from tests.test_ops_spacer_prefix_decode_920 import (SPACERS, library_table, synthetic_site,
                                                     write_cpg_site)

SITES = (1, 2, 3, 4, 5)


def _files(folder):
    """Every file below a folder with its bytes."""
    found = {}
    for root, _dirs, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, folder)] = handle.read()
    return found


def _run(tmp_path, name, **extra):
    """Decode the synthetic well; returns the report, the log lines and the output files."""
    root = tmp_path / "data"
    if not root.exists():
        stack, labels = synthetic_site()
        rng = np.random.default_rng(4)
        for site in SITES:
            noisy = np.clip(stack + rng.integers(0, 60 * site, stack.shape), 0, 65535)
            write_cpg_site(root, site, noisy.astype(np.uint16), labels)
        library_table(SPACERS).to_csv(tmp_path / "Barcodes.csv", index=False)
    lines = []
    out = P.run_prefix_decode(
        {"ops_layout": "cpg_cropped", "ops_library_mode": "spacer_prefix",
         "cpg_root": str(root / "images_corrected_cropped"),
         "cpg_phenotype_channels": ["CorrDNA"], "ops_library": str(tmp_path / "Barcodes.csv"),
         "ops_prefix_masks": str(root / "masks" / "{plate}_{well}_{site}_cells.tiff"),
         "ops_read_threshold": 10.0, "dst_root": str(tmp_path / name),
         **DIRECT_CALL_FALLBACKS, "ops_prefix_decoy_k": 4, **extra}, report=lines.append)
    return out, lines, _files(tmp_path / name)


@pytest.mark.parametrize("extra", [
    {"ops_prefix_fdr_calibration": "never", "ops_read_mode": "raw", "ops_store_field_cache": True,
     "ops_read_cache_floor": 5.0, "ops_prefix_minority_min_reads": 3,
     "ops_keep_multi_guide_cells": True},
    {"ops_prefix_threshold_tuning": "per_well_decoy", "ops_prefix_fdr_calibration": "never",
     "ops_prefix_tuning_grid": {"ops_read_threshold": [10, 400],
                                "ops_prefix_min_read_quality": [0, 0.5]},
     "ops_prefix_fdr_target_pct": 50.0, "ops_read_mode": "auto"},
], ids=["fixed", "tuned"])
def test_processes_write_what_one_process_writes(tmp_path, extra):
    one, one_lines, one_files = _run(tmp_path, "run", n_workers=1, **extra)
    os.rename(tmp_path / "run", tmp_path / "one")
    many, many_lines, many_files = _run(tmp_path, "run", n_workers=3, **extra)
    assert many_lines == one_lines and len(one_lines) > len(SITES)
    assert sorted(many_files) == sorted(one_files)
    images = (".png",)
    assert [name for name in one_files if not name.endswith(images)
            and one_files[name] != many_files[name]] == []
    assert one["sites"] == len(SITES) and one["totals"]["reads"] > 0
    timed = ("seconds", "seconds_per_well")
    assert repr({k: v for k, v in many.items() if k not in timed}) == \
        repr({k: v for k, v in one.items() if k not in timed})
    if extra.get("ops_store_field_cache"):
        assert {f"site{site:04d}" for site in SITES} <= {
            part for name in one_files for part in name.split(os.sep)}


def test_a_failing_site_stops_the_run_with_its_own_error(tmp_path):
    _run(tmp_path, "run", n_workers=1)
    os.remove(tmp_path / "data" / "masks" / "CP9_Well1_3_cells.tiff")
    with pytest.raises(ValueError, match="no cell labels"):
        _run(tmp_path, "bad", n_workers=2)


def test_the_ram_of_the_job_limits_the_processes(tmp_path, monkeypatch):
    from spacr import _mask_batches

    stack, labels = synthetic_site()
    write_cpg_site(tmp_path, 1, stack, labels)
    from spacr.cpg_cropped import cpg_cropped_index

    index = cpg_cropped_index(str(tmp_path / "images_corrected_cropped"))
    run = {"index": index, "cycles": 12, "pinned": {"cpg_sbs_bases": ["G", "T", "A", "C"]}}
    need = stack.nbytes * P._SITE_WORKER_RAM
    assert P._site_workers(run, 9, {"n_workers": 1}) == 1
    monkeypatch.setattr(_mask_batches, "_cgroup_headroom_bytes", lambda: None)
    assert P._site_workers(run, 9, {"n_workers": 6}) == 6
    assert P._site_workers(run, 4, {"n_workers": 6}) == 4
    for room, workers in ((3.5, 3), (0.2, 1)):
        monkeypatch.setattr(_mask_batches, "_cgroup_headroom_bytes", lambda room=room: int(room * need))
        monkeypatch.setattr(_mask_batches, "_cgroup_limit_bytes", lambda room=room: int(room * need))
        assert P._site_workers(run, 9, {"n_workers": 6}) == workers


def _whole_field(stack, floor, margin=5):
    """The spots of a field filtered whole, by scipy."""
    planes = np.stack([np.stack([np.clip(-ndimage.gaussian_laplace(
        stack[c, :, :, k].astype(np.float32), 1.0), 0, None) for k in range(stack.shape[3])])
        for c in range(stack.shape[0])])
    score = np.zeros(stack.shape[1:3], np.float32)
    for k in range(stack.shape[3]):
        score += planes[:, k].std(axis=0)
    score /= np.float32(stack.shape[3])
    hits = (score == ndimage.maximum_filter(score, 5, mode="nearest")) & (score > 0)
    ys, xs = np.nonzero(hits)
    order = np.argsort(score[ys, xs])[::-1]
    ys, xs = ys[order], xs[order]
    rise = (score - ndimage.minimum_filter(score, size=5))[ys, xs]
    keep = ((rise > floor) & (ys >= margin) & (ys < score.shape[0] - margin)
            & (xs >= margin) & (xs < score.shape[1] - margin))
    values = np.array([planes[:, :, y - 1:y + 2, x - 1:x + 2].max(axis=(2, 3))
                       for y, x in zip(ys[keep], xs[keep])], np.float32)
    return np.column_stack([ys, xs])[keep], rise[keep], values


@pytest.mark.parametrize("rows", [31, 256, 257, 300, 600])
@pytest.mark.parametrize("levels", [4000, 3])
def test_the_spots_of_a_banded_field_are_those_of_the_whole_field(rows, levels):
    rng = np.random.default_rng(rows + levels)
    stack = (rng.integers(0, levels, (3, rows, 60, 2)) * (12000 // levels)).astype(np.uint16)
    for got, want in zip(P._spot_candidates(stack, floor=50.0), _whole_field(stack, 50.0)):
        assert len(want) > 5 and got.dtype == want.dtype and np.array_equal(got, want)


@pytest.mark.parametrize("shape", [(1, 2, 3, 1), (2, 9, 70, 2), (1, 120, 7, 1)])
@pytest.mark.parametrize("sigma", [0.7, 1.0, 2.3])
def test_the_compiled_filter_is_scipys(shape, sigma):
    stack = np.random.default_rng(1).integers(0, 65535, shape).astype(np.uint16)
    got = P._spot_planes(stack, sigma)
    for c, k in itertools.product(range(shape[0]), range(shape[3])):
        want = np.clip(-ndimage.gaussian_laplace(stack[c, :, :, k].astype(np.float32), sigma), 0, None)
        assert np.array_equal(got[c, k], want)


@pytest.mark.parametrize("length,letters,count", [(6, "ACGT", 200), (4, "ACGTN", 90),
                                                  (40, "AC", 60), (2, "ACGT", 9), (1, "AC", 2)])
def test_distance_profiles_count_every_pair(length, letters, count):
    rng = np.random.default_rng(length)

    def draw():
        """Random barcodes, half of them a few substitutions from one another."""
        base = ["".join(rng.choice(list(letters), length)) for _ in range(count // 2 + 1)]
        for entry in list(base):
            near = list(entry)
            for position in rng.integers(0, length, 2):
                near[position] = str(rng.choice(list(letters)))
            base.append("".join(near))
        return base

    first = draw()
    guides = tuple(sorted({*first, "ACGTACG"}))
    barcodes = tuple(sorted({*draw(), *first[:count // 3]}))
    want = [[sum(len(g) == len(b) and sum(x != y for x, y in zip(g, b)) == d for b in barcodes)
             for d in (1, 2, 3)] for g in guides]
    assert S._barcode_distance_profiles(guides, barcodes).tolist() == want


def test_without_numba_the_filter_gives_the_same_values(monkeypatch):
    from spacr import measure

    stack = np.random.default_rng(2).integers(0, 65535, (2, 23, 31, 2)).astype(np.uint16)
    compiled = P._spot_planes(stack, 1.0)
    monkeypatch.setitem(measure._COMPILED, P._spot_image_kernel, P._spot_image_kernel)
    assert np.array_equal(P._spot_planes(stack, 1.0), compiled)
    impulse = np.eye(1, 17, 8)[0]
    smooth, second = (ndimage.gaussian_filter1d(impulse, 1.0, order=order)[8:13] for order in (0, 2))
    plain = np.empty((23, 31), np.float32)
    P._spot_image_kernel(stack[0, :, :, 1].astype(np.float32), smooth, second, plain)
    assert np.array_equal(plain, compiled[0, 1])


def test_the_cell_tables_of_the_fields_come_in_order_from_processes(tmp_path):
    from spacr import cpg_full

    paths = []
    for field in range(8):
        cells = np.zeros((40, 40), np.int32)
        cells[2 + field:20, 3:30] = field + 1
        paths.append(str(tmp_path / f"{field}.npz"))
        np.savez(paths[-1], cells=cells, nuclei=np.where(np.indices(cells.shape)[1] < 12, cells, 0))
    tables = list(cpg_full._field_boxes(paths, 1600, {"n_workers": 2}))
    assert [int(t["label"].iloc[0]) for t in tables] == list(range(1, 9))
    assert [int(t["area"].iloc[0]) for t in tables] == [(18 - f) * 27 for f in range(8)]
    for table, alone in zip(tables, cpg_full._field_boxes(paths, 1600, {"n_workers": 1})):
        assert table.equals(alone)
