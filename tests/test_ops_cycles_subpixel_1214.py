"""Item 1214 lane 2a part C: subpixel cycle registration, the weak-cycle
estimate, and the G1a / G1b statistics.

A synthetic field renders the same reads in every cycle, each read bright
in one base channel per cycle, with every plane displaced by a known
subpixel offset. ``align_field`` then has to move every plane back onto the
reference cycle's first channel.
"""
import numpy as np
import pytest
from scipy import ndimage

from spacr import settings as S
from spacr.ops_cycles import (SUBPIXEL_MODES, _shift_into, _spot_image,
                              _translate, align_field, cycle_mismatch_share,
                              plane_residuals, residual_summary,
                              subpixel_offset)


def _render(size, positions, amplitudes, offset):
    image = np.zeros((size, size), np.float32)
    for (py, px), amp in zip(positions + offset, amplitudes):
        iy, ix = int(round(py)), int(round(px))
        ys = np.arange(iy - 4, iy + 5)
        xs = np.arange(ix - 4, ix + 5)
        if ys[0] < 0 or xs[0] < 0 or ys[-1] >= size or xs[-1] >= size:
            continue
        image[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] += amp * np.exp(
            -((ys[:, None] - py) ** 2 + (xs[None, :] - px) ** 2) / 2.0)
    return image


def _field(truth, *, seed=0, size=256, reads=600, weak_cycle=None,
           weak_scale=1 / 25):
    rng = np.random.default_rng(seed)
    cycles, channels = truth.shape[:2]
    positions = rng.uniform(16, size - 16, (reads, 2))
    bases = rng.integers(0, channels, (reads, cycles))
    amplitudes = rng.lognormal(np.log(600), 0.5, reads)
    background = ndimage.gaussian_filter(rng.normal(0, 1, (size, size)), 12)
    background = (background - background.min()) / np.ptp(background) * 200 + 100
    planes = {}
    for c in range(cycles):
        planes[c + 1] = []
        for k in range(channels):
            chosen = bases[:, c] == k
            scale = weak_scale if weak_cycle == c + 1 else 1.0
            image = _render(size, positions[chosen], amplitudes[chosen] * scale,
                            truth[c, k])
            image += ndimage.shift(background, truth[c, k], order=3, mode="nearest")
            image += rng.normal(0, 12, image.shape)
            planes[c + 1].append(np.clip(image, 0, None).astype(np.float32))
    return planes


def _errors(field, truth):
    applied = {(c, k): np.add(field.cycle_shifts[c], shift)
               for c in field.kept
               for k, shift in enumerate(field.channel_shifts[c])}
    frame = truth[0, 0] + applied[(1, 0)]
    return {(c, k): float(np.hypot(*(truth[c - 1, k] + a - frame)))
            for (c, k), a in applied.items()}


def _chromatic(seed=3, cycles=6, channels=4):
    rng = np.random.default_rng(seed)
    stage = np.concatenate([[[0.0, 0.0]], rng.uniform(-6, 6, (cycles - 1, 2))])
    chroma = rng.uniform(-1.5, 1.5, (channels, 2))
    return stage[:, None, :] + chroma[None, :, :]


def test_a_cycle_shifted_0_6_px_is_recovered_subpixel():
    truth = np.zeros((5, 4, 2))
    truth[3] = (0.6, -0.6)
    planes = _field(truth, seed=1)
    old = _errors(align_field(planes, gpu=False, channel_mode="spots_refine"), truth)
    new = _errors(align_field(planes, gpu=False, channel_mode="spots_refine",
                              subpixel="per_plane"), truth)
    assert min(old[(4, k)] for k in range(4)) > 0.5
    assert max(new.values()) < 0.1


def test_a_weak_cycle_takes_the_summed_base_estimate():
    truth = _chromatic()
    planes = _field(truth, seed=2, weak_cycle=4)
    old_field = align_field(planes, gpu=False, channel_mode="spots_refine")
    new_field = align_field(planes, gpu=False, channel_mode="spots_refine",
                            subpixel="per_plane")
    old, new = _errors(old_field, truth), _errors(new_field, truth)
    assert sorted(new_field.weak_planes) == [(4, k) for k in range(4)]
    assert old_field.weak_planes == ()
    assert max(old[(4, k)] for k in range(4)) >= 1.0
    assert max(new[(4, k)] for k in range(4)) < 0.5
    assert max(new.values()) < 0.2


def test_a_weak_cycle_without_a_summed_estimate_keeps_its_integer_answer():
    truth = _chromatic()
    planes = _field(truth, seed=2, weak_cycle=4, weak_scale=1 / 400)
    field = align_field(planes, gpu=False, channel_mode="spots_refine",
                        subpixel="per_plane")
    if 4 in field.kept:
        assert sorted(field.unmeasured_planes) == [(4, k) for k in range(4)]
        totals = np.array([np.add(field.cycle_shifts[4], shift)
                           for shift in field.channel_shifts[4]])
        fractions = totals - np.floor(totals)
        assert np.allclose(fractions, fractions[0], atol=1e-6)


def test_residuals_are_reported_and_a_shifted_plane_fails():
    truth = _chromatic(seed=5)
    planes = _field(truth, seed=4)
    field = align_field(planes, gpu=False, channel_mode="spots_refine",
                        subpixel="per_plane")
    filtered = np.stack([[_spot_image(p) for p in cycle] for cycle in field.stack])
    residuals = plane_residuals(filtered)
    distance = np.hypot(residuals[..., 0], residuals[..., 1])
    assert residuals.shape == (len(field.kept), 4, 3)
    assert np.nanmax(distance) < 0.2
    filtered[3, 2] = np.roll(filtered[3, 2], 2, axis=1)
    moved = plane_residuals(filtered)
    assert abs(moved[3, 2, 1] + 2.0) < 0.2
    summary = residual_summary({c: moved[i][None] for i, c in enumerate(field.kept)})
    assert summary["over_limit"] == 1
    assert summary["per_cycle"][4]["over_limit"] == 1
    assert summary["per_cycle"][2]["over_limit"] == 0


def test_the_well_report_summarises_the_field_residuals():
    from spacr.ops_engine import _cycle_residual_record, cycle_residual_report

    good = np.zeros((2, 4, 3), np.float32)
    bad = good.copy()
    bad[1, 3] = (0.0, 0.9, 0.8)
    bad[0, 0] = np.nan
    results = [{"cycle_residuals": _cycle_residual_record((1, 2), good)},
               {"cycle_residuals": _cycle_residual_record((1, 2), bad)},
               {"skipped": "2 usable cycles"}]
    report = cycle_residual_report(results)
    assert report["fields"] == 2 and report["fields_over_limit"] == 1
    assert report["planes"] == 15 and report["unmeasured"] == 1
    assert report["per_cycle"][2]["max_px"] == pytest.approx(0.9)


def test_subpixel_offset_reads_a_known_fraction():
    rng = np.random.default_rng(7)
    positions = rng.uniform(16, 240, (400, 2))
    amplitudes = np.full(400, 500.0)
    target = _spot_image(_render(256, positions, amplitudes, np.zeros(2)))
    moving = _spot_image(_render(256, positions, amplitudes, np.array([0.35, -0.8])))
    dy, dx, ncc = subpixel_offset(target, moving)
    assert dy == pytest.approx(-0.35, abs=0.05)
    assert dx == pytest.approx(0.8, abs=0.05)
    assert ncc > 0.9


def test_the_linear_shift_matches_ndimage_away_from_the_edge():
    image = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    out = np.empty_like(image)
    _shift_into(out, image, 2.3, -1.6)
    reference = ndimage.shift(image, (2.3, -1.6), order=1, mode="constant", cval=0)
    assert np.allclose(out[4:-4, 4:-4], reference[4:-4, 4:-4], atol=1e-5)
    _shift_into(out, image, 3.0, -2.0)
    assert np.array_equal(out, _translate(image, 3, -2))


def test_old_stamps_keep_whole_pixel_shifts():
    from spacr.ops_engine import _registration_settings
    from spacr.ops_settings import OPS_DEFAULTS

    assert OPS_DEFAULTS["ops_cycle_subpixel"] == "per_plane"
    assert S.DEFAULT_CHANGES[1168] == {"ops_cycle_subpixel": "off"}
    old = {"plate": "P1"}
    S._fold_older_defaults(old, 1166)
    assert old["ops_cycle_subpixel"] == "off"
    assert _registration_settings(old)["subpixel"] == "off"
    assert _registration_settings({})["subpixel"] == "per_plane"
    new = {"plate": "P1"}
    S._fold_older_defaults(new, S.SETTINGS_SCHEMA_VERSION)
    assert "ops_cycle_subpixel" not in new
    truth = np.zeros((3, 4, 2))
    truth[1] = (0.6, 0.4)
    field = align_field(_field(truth, seed=9), gpu=False, channel_mode="spots_refine")
    assert field.subpixel == "off"
    assert all(isinstance(v, int) for per in field.channel_shifts.values()
               for pair in per for v in pair)


def test_an_unknown_subpixel_mode_is_refused():
    from spacr.ops_engine import _registration_settings

    assert set(SUBPIXEL_MODES) == {"off", "per_plane", "cycle_channel"}
    with pytest.raises(ValueError, match="ops_cycle_subpixel"):
        _registration_settings({"ops_cycle_subpixel": "spline"})
    with pytest.raises(ValueError, match="subpixel"):
        align_field({1: [np.zeros((8, 8))]}, gpu=False, subpixel="spline")


def test_mismatches_planted_at_one_cycle_raise_its_share():
    rng = np.random.default_rng(1)
    guides = ["".join(rng.choice(list("ACGT"), 11)) for _ in range(2000)]
    reads = []
    for i, guide in enumerate(guides):
        cycle = 5 if i % 10 < 3 else int(rng.integers(0, 11))
        if i % 2:
            base = "A" if guide[cycle] != "A" else "C"
            reads.append(guide[:cycle] + base + guide[cycle + 1:])
        else:
            reads.append(guide)
    share = cycle_mismatch_share(reads, guides)
    assert share["n_cycles"] == 11 and share["single_mismatch_reads"] == 1000
    assert share["ratio_to_uniform"][5] > 2.0
    assert max(r for i, r in enumerate(share["ratio_to_uniform"]) if i != 5) < 1.5
    assert sum(share["share"]) == pytest.approx(1.0)
    assert cycle_mismatch_share(["ACGT"], [""])["single_mismatch_reads"] == 0
