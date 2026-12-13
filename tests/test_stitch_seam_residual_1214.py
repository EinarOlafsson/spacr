"""Item 1214 (G2a): the sequencing stitch places tiles where their overlaps agree.

The audit of Funk plate A wells A1 and B1 (80 seams) measured each seam's
overlap after placement: median 0.81 to 0.86 px, signed mean +0.80 px along
the tile axis and about 0 across it, while the stitch log reported a 0.20 px
residual. That residual is the fit residual: each edge's shift against the
solve made from those same shifts, so a bias every edge shares is invisible
to it. The strip phase correlation's whole-pixel shift was the biased input.

These tests hold four things: on a tile grid with a known fractional pitch
the whole-pixel model leaves a systematic seam residual and the overlap
model (``ops_stitch_subpixel``) brings it under 0.2 px; the measured seam
residual sees a bias that the fit residual does not; settings stamped before
the schema row replay the whole-pixel model with the same placements; and,
where the Funk example tiles are present, the before and after numbers on
real seams.
"""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from spacr import ops_register
from spacr.ops_layout import round_well_layout
from spacr.ops_stitch import stitch_well

TILE = 384
OVERLAP = 54
SIGMA = 2.5
SCHEMA_1214 = 1172


def _grid(pitch: float, sites: int = 21, seed: int = 3):
    """A round well of blob tiles laid out at a fractional ``pitch``.

    The blobs are Gaussians at continuous positions, so a tile at a
    fractional origin is rendered exactly rather than interpolated, with
    Poisson noise drawn per tile: a whitened phase correlation of
    noise-free blobs has no high frequencies to read.

    :param pitch: the true distance between neighbouring tiles, both axes.
    :param sites: the number of fields of the round layout.
    :param seed: the blob positions' seed.
    :returns: ``(layout, read, origins)``.
    """
    layout = round_well_layout(sites)
    rng = np.random.default_rng(seed)
    rows, columns = max(layout.heights), layout.columns
    extent = (pitch * rows + TILE + 40, pitch * columns + TILE + 40)
    count = int(extent[0] * extent[1] / 250)
    centres = rng.random((count, 2)) * np.asarray(extent)
    first_row = min(row for _column, row in layout.positions())
    axis = np.arange(TILE, dtype=float)
    origins = {}
    for site in range(layout.site_count):
        column, row = layout.position(site)
        origins[site] = ((row - first_row) * pitch + 20.0, column * pitch + 20.0)

    def read(site):
        top, left = origins[site]
        inside = ((centres[:, 0] > top - 12) & (centres[:, 0] < top + TILE + 12)
                  & (centres[:, 1] > left - 12) & (centres[:, 1] < left + TILE + 12))
        ys = centres[inside, 0] - top
        xs = centres[inside, 1] - left
        gy = np.exp(-(axis[None, :] - ys[:, None]) ** 2 / (2 * SIGMA ** 2))
        gx = np.exp(-(axis[None, :] - xs[:, None]) ** 2 / (2 * SIGMA ** 2))
        clean = 1000.0 * gy.T @ gx + 40.0
        return np.random.default_rng(seed * 1000 + site).poisson(clean).astype(float)

    return layout, read, origins


def _stitch(read, layout, **options):
    return stitch_well(read, layout, overlap=OVERLAP, tolerance=4, gpu=False,
                       **options)


def _one_pixel_short(monkeypatch, pitch: float):
    """Make the strip phase correlation one whole pixel short along the tile axis.

    This is the Funk A1 observation: a seam whose overlapping pixels agree
    at 1268.2 px came back from the strip phase correlation as 1267. Each
    pair's strip shift is replaced by the true one rounded, less one pixel
    along the axis, so every edge carries the same bias.

    :param pitch: the grid's true pitch.
    """
    original = ops_register.phase_correlate
    lead = TILE - ops_register._edge_band(TILE, ops_register.STRIP_FRACTION)
    along = int(round(pitch - lead)) - 1

    def short(first, second, **kwargs):
        found = original(first, second, **kwargs)
        along_rows = kwargs.get("expected", (0, 0))[0] != 0
        return dataclasses.replace(found, dy=along if along_rows else 0,
                                   dx=0 if along_rows else along)

    monkeypatch.setattr(ops_register, "phase_correlate", short)


def test_overlap_shift_recovers_a_fractional_shift():
    """The overlap measurement is exact to a few hundredths on blobs."""
    for true in (330.0, 330.25, 330.5, 330.8, 331.3):
        _, read_at, origins_at = _grid(true)
        a, b = read_at(0), read_at(1)
        dy = origins_at[1][0] - origins_at[0][0]
        dx = origins_at[1][1] - origins_at[0][1]
        found = ops_register.register_edge(a, b, "vertical", expected_overlap=OVERLAP,
                                           tolerance=4, gpu=False, measure=True)
        assert found.accepted
        assert isinstance(found.dy, int) and isinstance(found.dx, int)
        assert found.overlap_dy == pytest.approx(dy, abs=0.05)
        assert found.overlap_dx == pytest.approx(dx, abs=0.05)


def test_a_fractional_pitch_leaves_a_seam_residual_only_in_the_whole_pixel_model():
    """True pitch 330.45 px: whole-pixel edges leave seams up to a pixel off;
    the overlap model brings every seam under 0.2 px."""
    layout, read, _ = _grid(330.45)
    old = _stitch(read, layout, subpixel=False)
    new = _stitch(read, layout, subpixel=True)
    before, after = old.seam_statistic(), new.seam_statistic()
    assert before["seams"] == after["seams"] > 20
    assert before["median_px"] > 0.3
    assert before["p95_px"] > 0.6
    assert after["median_px"] < 0.2
    assert after["p95_px"] < 0.2
    assert abs(after["along_mean_px"]) < 0.05
    assert abs(after["across_mean_px"]) < 0.05
    assert float(np.median(new.residuals)) < 0.2


def test_the_measured_residual_sees_a_bias_the_fit_residual_cannot(monkeypatch):
    """A strip phase correlation one pixel short on every seam (the Funk case):
    the fit residual stays near 0 because every edge agrees with every other;
    the measured seam residual reports +0.8 px along the axis; the overlap
    model removes it."""
    _one_pixel_short(monkeypatch, 330.8)
    layout, read, _ = _grid(330.8)
    old = _stitch(read, layout, subpixel=False)
    assert float(np.median(old.residuals)) < 0.05
    seams = old.seam_statistic()
    assert seams["along_mean_px"] == pytest.approx(0.8, abs=0.05)
    assert seams["along_sd_px"] < 0.05
    assert seams["median_px"] == pytest.approx(0.8, abs=0.05)
    assert abs(seams["across_mean_px"]) < 0.05
    summary = old.summary()
    assert "fit residual median 0.00 px" in summary
    assert "measured seam residual median 0.8" in summary
    new = _stitch(read, layout, subpixel=True)
    assert new.seam_statistic()["median_px"] < 0.2
    assert abs(new.seam_statistic()["along_mean_px"]) < 0.05


def test_the_whole_pixel_model_places_tiles_as_before_item_1214():
    """``subpixel=False`` keeps the integer edges and the placements bit for
    bit; measuring the seams adds the statistic and changes nothing else."""
    layout, read, _ = _grid(330.45)
    measured = _stitch(read, layout, subpixel=False, measure_seams=True)
    plain = _stitch(read, layout, subpixel=False, measure_seams=False)
    assert measured.placements == plain.placements
    assert {pair: one.shift for pair, one in measured.edges.items()} == {
        pair: one.shift for pair, one in plain.edges.items()}
    assert all(isinstance(value, int) for one in measured.edges.values()
               for value in one.shift)
    assert plain.seam_statistic()["seams"] == 0
    assert "measured seam residual n/a" in plain.summary()


def test_a_worker_process_task_refines_as_the_serial_loop_does():
    """The parallel edges (item 936) send the same keywords to each task."""
    from spacr.ops_stitch import _edge_task

    layout, read, _ = _grid(330.45)
    a, b = read(0), read(1)
    band = ops_register._edge_band(TILE, ops_register.STRIP_FRACTION)
    options = {"expected_overlap": OVERLAP, "tolerance": 4, "gpu": False,
               "refine": True, "measure": True}
    pair, found = _edge_task(((0, 1), a[-band:, :], b[:band, :], "vertical",
                              TILE, options))
    serial = ops_register.register_edge(a, b, "vertical", expected_overlap=OVERLAP,
                                        tolerance=4, gpu=False, refine=True)
    assert pair == (0, 1)
    assert found.shift == serial.shift
    assert found.dy == pytest.approx(330.45, abs=0.05)


def _csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Key", "Value"])
        writer.writerows(rows)
    return str(path)


def test_settings_stamped_before_the_row_replay_the_whole_pixel_stitch(tmp_path):
    """Schema row 1172: ops_stitch_subpixel False before, True after."""
    from spacr.cli import resolve_module, resolve_settings
    from spacr.ops_engine import _stitch_subpixel
    from spacr.settings import (DEFAULT_CHANGES, REPLAY_OLD_SETTINGS_KEY,
                                SETTINGS_VERSION_KEY)

    assert DEFAULT_CHANGES[SCHEMA_1214] == {"ops_stitch_subpixel": False}
    module = resolve_module("ops")
    old = _csv(tmp_path / "old.csv", [(SETTINGS_VERSION_KEY, str(SCHEMA_1214 - 1)),
                                      (REPLAY_OLD_SETTINGS_KEY, "True"),
                                      ("plate", "P1")])
    new = _csv(tmp_path / "new.csv", [(SETTINGS_VERSION_KEY, str(SCHEMA_1214)),
                                      (REPLAY_OLD_SETTINGS_KEY, "True"),
                                      ("plate", "P1")])
    assert _stitch_subpixel(resolve_settings(module, old)) is False
    assert _stitch_subpixel(resolve_settings(module, new)) is True
    assert _stitch_subpixel({}) is True


def test_the_stitch_report_names_both_residuals():
    """The run report carries the fit residual and the measured one, labelled."""
    from spacr.ops_engine import _seam_residual_text, _stitch_residuals

    layout, read, _ = _grid(330.45)
    report = _stitch_residuals(_stitch(read, layout, subpixel=False),
                               {"ops_stitch_subpixel": False})
    assert report["fit_residual_median_px"] == report["residual_median_px"]
    assert report["stitch_subpixel"] is False
    seams = report["measured_seam_residual"]
    assert set(seams) == {"seams", "median_px", "p95_px", "along_mean_px",
                          "along_sd_px", "across_mean_px", "across_sd_px"}
    text = _seam_residual_text(report)
    assert text.startswith("fit residual median ")
    assert "measured seam residual median " in text
    assert seams["seams"] > 20


FUNK = (Path.home() / ".cache/spacr/example_data/ops_e2e/ops_testdata_funk2022_A1/"
        "20200202_6W-LaC024A/sequencing/images/input/c1")


@pytest.mark.skipif(not FUNK.is_dir(), reason="Funk OPS e2e test data not downloaded")
def test_funk_a1_seams_before_and_after():
    """Funk plate A well A1, sites 321, 322, 331 and 332 (four seams), cycle 1
    DAPI. Measured 2026-12-11: whole-pixel model median 1.12 px, along mean
    +1.13 px, across mean -0.03 px, fit residual 0.00 px; overlap model
    median 0.05 px."""
    import tifffile

    sites = [321, 322, 331, 332]
    tiles = {}
    for site in sites:
        path = next(FUNK.glob(f"*DAPI*_Site-{site}.tif"))
        tiles[site] = tifffile.imread(path)[0]
    layout = round_well_layout()
    options = dict(overlap=213, tolerance=4, gpu=False, sites=sites)
    old = stitch_well(tiles.__getitem__, layout, subpixel=False, **options)
    new = stitch_well(tiles.__getitem__, layout, subpixel=True, **options)
    before, after = old.seam_statistic(), new.seam_statistic()
    assert before["seams"] == after["seams"] == 4
    assert float(np.median(old.residuals)) < 0.05
    assert before["along_mean_px"] > 0.7
    assert abs(before["across_mean_px"]) < 0.2
    assert after["median_px"] < 0.3
    assert abs(after["along_mean_px"]) < 0.1
