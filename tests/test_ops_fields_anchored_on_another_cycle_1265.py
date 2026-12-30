"""A sequencing field the reference cycle cannot place (item 1265).

A 13-field round well is cut from one planted plate. The stage returns to every
field with an error: each cycle has its own shift (up to 12 px), and each field
one of its own on top of it, so a place taken in another cycle without that
shift is wrong by up to 12 px. The place of every tile of every cycle is known.
Cellpose is replaced by a threshold; the rest is the shipped code.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from scipy import ndimage

from spacr import ops_engine, ops_settings
from spacr.ops_layout import round_well_layout
from spacr.ops_sbs import BASES

TILE, OVERLAP, MARGIN, CYCLES, FIELDS = 384, 120, 40, 4, 13
STEP = TILE - OVERLAP
#: The stage error of each cycle.
CYCLE_SHIFT = {1: (0, 0), 2: (9, -7), 3: (-11, 6), 4: (5, 12)}
NAMES = ("CY3", "A594", "CY5", "CY7")
#: A field with two neighbours, neither of which hangs on it alone.
LOST = 3


class _ThresholdModel:
    """Nuclei are the bright discs of the composite."""

    def eval(self, image, batch_size=8, resample=True, channels=None,
             channel_axis=None, z_axis=None, normalize=True, rescale=None,
             diameter=None, flow_threshold=0.4, cellprob_threshold=0.0,
             do_3D=False, anisotropy=None, flow3D_smooth=0,
             stitch_threshold=0.0, min_size=15, max_size_fraction=0.4,
             niter=None, augment=False, tile_overlap=0.1, bsize=None,
             compute_masks=True, progress=None):
        """Label the discs of one composed window."""
        return (ndimage.label(np.asarray(image) > 7000)[0],)


def _smear(plane):
    """A plane the stage moved through while it was exposed: 90 px along x, 30 along y."""
    return ndimage.uniform_filter(np.asarray(plane, float), (30, 90)).astype(np.uint16)


class _Plate:
    """The planted plate: nuclei, codes and the corner of every tile of every cycle."""

    def __init__(self):
        """Draw the plate once."""
        rng = np.random.default_rng(1265)
        self.layout = round_well_layout(FIELDS)
        rows = [row for _column, row in self.layout.positions()]
        height = STEP * (max(rows) - min(rows)) + TILE + 2 * MARGIN
        width = STEP * (self.layout.columns - 1) + TILE + 2 * MARGIN
        self.corner = {}
        for site, (column, row) in enumerate(self.layout.positions()):
            for cycle, (dy, dx) in CYCLE_SHIFT.items():
                own = rng.integers(-1, 2, 2)
                self.corner[(site, cycle)] = (
                    (row - min(rows)) * STEP + MARGIN + dy + int(own[0]),
                    column * STEP + MARGIN + dx + int(own[1]))
        self.nuclei, self.codes = [], []
        while len(self.nuclei) < 110:
            y, x = (float(v) for v in rng.uniform(0, [height, width]))
            inside = any(t + 45 <= y < t + TILE - 45 and l + 45 <= x < l + TILE - 45
                         for (_s, c), (t, l) in self.corner.items() if c == 1)
            if not inside or any(math.hypot(y - a, x - b) < 34 for a, b in self.nuclei):
                continue
            code = "".join(BASES[i] for i in rng.integers(0, 4, CYCLES))
            if len(set(code)) == 1:
                continue
            self.nuclei.append((y, x))
            self.codes.append(code)
        dots = np.zeros((height, width))
        count = (height * width) // 300
        dots[rng.integers(0, height, count), rng.integers(0, width, count)] = 1.0
        self.dapi = ndimage.gaussian_filter(dots, 3.0) * (1200 * 2 * math.pi * 9.0) + 40.0
        yy, xx = np.mgrid[:height, :width]
        for y, x in self.nuclei:
            self.dapi[(yy - y) ** 2 + (xx - x) ** 2 <= 36] += 8000.0
        texture = ndimage.gaussian_filter(rng.random((height, width)), 3)
        texture = (texture - texture.min()) / np.ptp(texture) * 600 + 200
        self.bases = {}
        for cycle in CYCLE_SHIFT:
            for k in range(4):
                plane = texture + rng.normal(0, 10, texture.shape)
                for (cy, cx), code in zip(self.nuclei, self.codes):
                    if code[cycle - 1] == BASES[k]:
                        for angle in (0.4, 2.5, 4.5):
                            y = int(round(cy + 9 * math.sin(angle)))
                            x = int(round(cx + 9 * math.cos(angle)))
                            plane[y - 1:y + 2, x - 1:x + 2] += 6000.0
                self.bases[(cycle, k)] = np.clip(plane, 0, 65535)

    def write(self, root, *, stained=tuple(CYCLE_SHIFT), smeared=(), absent=(), off={}):
        """Write the tiles.

        :param stained: the cycles with a DAPI plane.
        :param smeared: ``(site, cycle)`` tiles smeared in every channel.
        :param absent: ``(site, cycle)`` tiles not written.
        :param off: ``(site, cycle) -> (dy, dx)``, a further stage error of a tile.
        """
        noise = np.random.default_rng(7)
        for (site, cycle), (top, left) in self.corner.items():
            if (site, cycle) in absent:
                continue
            top, left = np.add((top, left), off.get((site, cycle), (0, 0)))
            folder = root / f"c{cycle}"
            folder.mkdir(parents=True, exist_ok=True)
            cut = (slice(top, top + TILE), slice(left, left + TILE))
            planes = [np.clip(noise.poisson(self.dapi[cut]), 0, 65535)] if cycle in stained else []
            planes += [self.bases[(cycle, k)][cut] for k in range(4)]
            planes = [p.astype(np.uint16) for p in planes]
            if (site, cycle) in smeared:
                planes = [_smear(p) for p in planes]
            names = (("DAPI",) if cycle in stained else ()) + NAMES
            tifffile.imwrite(folder / f"10X_c{cycle}_A1_{'-'.join(names)}_Site-{site}.tif",
                             np.stack(planes))
        return str(root)


@pytest.fixture(scope="module")
def plate():
    """The planted plate."""
    return _Plate()


@pytest.fixture(autouse=True)
def _small_well(monkeypatch):
    """The window size of the fixture and the threshold in place of Cellpose."""
    monkeypatch.setattr(ops_engine, "_RASTER_OVERLAP", OVERLAP)
    monkeypatch.setitem(ops_settings.OPS_DEFAULTS, "ops_raster_overlap", OVERLAP)
    monkeypatch.setattr(ops_engine, "_WINDOW", 384)
    monkeypatch.setattr(ops_engine, "_WINDOW_OVERLAP", 48)
    monkeypatch.setattr(ops_engine, "_cellpose_model", lambda settings, gpu: _ThresholdModel())


def _run(plate, raw, out, phases=("stitch",), **extra):
    """One run; every field may be left out unless ``extra`` says otherwise."""
    settings = {"genotype_source": raw, "dst_root": str(out), "plate": "p", "ops_gpu": False,
                "n_workers": 1, "ops_max_failed_field_share": 1.0,
                "ops_decode_threshold_mode": "manual", "ops_decode_preset": "none",
                "ops_decoy_library_k": 0, "ops_decoys_declared_off": True,
                "ops_min_top_share": 0.0, "ops_footprint": 10.0,
                "ops_read_neighbour_reach": None, **extra}
    return ops_engine.run_ops(settings, phases=phases, library=sorted(set(plate.codes)))


def _geometry(result):
    """The well's stored geometry."""
    return ops_engine._well_rows(result["db"], "ops_geometry", "p", "A1")


def _errors(plate, frame, cycle_of=None):
    """``site -> distance`` in pixels of each stored place from the planted one.

    The well frame is the plate less one offset, taken from the fields of the
    reference cycle, so an anchored field cannot hide in it.
    """
    cycle_of = cycle_of or {}
    stored = {int(r.site): np.array([r.y, r.x]) for r in frame.itertuples()}
    offset = np.median([np.array(plate.corner[(s, 1)]) - p for s, p in stored.items()
                        if s not in cycle_of], axis=0)
    return {s: float(np.hypot(*(np.array(plate.corner[(s, cycle_of.get(s, 1))]) - offset - p)))
            for s, p in stored.items()}


def _called(plate, result, frame):
    """``planted nucleus -> called guide`` of the run, by position."""
    offset = np.median([np.array(plate.corner[(int(r.site), 1)]) - (r.y, r.x)
                        for r in frame.itertuples()
                        if "anchor_cycle" not in frame or r.anchor_cycle == 1], axis=0)
    objects = ops_engine._well_rows(result["db"], "ops_objects", "p", "A1")
    calls = ops_engine._well_rows(result["db"], "ops_barcodes", "p", "A1")
    rows = objects.merge(calls, on="object_id")
    out = {}
    for y, x, guide in zip(rows["centroid_y"], rows["centroid_x"], rows["mapped_guide"]):
        away = np.hypot(*(np.array(plate.nuclei) - offset - (y, x)).T)
        assert away.min() < 3, (y, x, away.min())
        out[int(away.argmin())] = guide
    return out


def _in_field(plate, site, margin=45):
    """The planted nuclei that only ``site`` images, away from its border."""
    def holds(corner, y, x, by):
        """Whether a tile holds a point, ``by`` px from its border."""
        return all(c + by <= v < c + TILE - by for c, v in zip(corner, (y, x)))
    return [i for i, (y, x) in enumerate(plate.nuclei)
            if holds(plate.corner[(site, 1)], y, x, margin)
            and not any(holds(plate.corner[(s, 1)], y, x, 0) for s in range(FIELDS) if s != site)]


def test_a_well_without_a_lost_field_is_stored_as_before(plate, tmp_path):
    """The rows are the solve of the reference cycle, less its corner, and nothing else."""
    from spacr.ops_stitch import stitch_well

    raw = plate.write(tmp_path / "raw")
    result = _run(plate, raw, tmp_path / "out")
    report = result["wells"]["A1"]
    frame = _geometry(result)
    assert list(frame.columns) == ["plate", "well", "cycle", "site", "y", "x", "origin_y",
                                   "origin_x", "tile_height", "tile_width"]
    tiles = {s: tifffile.imread(os.path.join(
        raw, "c1", f"10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-{s}.tif"))[0].astype(np.float32)
        for s in range(FIELDS)}
    settings = {}
    solved = stitch_well(tiles, plate.layout, overlap=OVERLAP,
                         tolerance=ops_engine._STITCH_TOLERANCE, gpu=False,
                         sites=list(range(FIELDS)), precision=report["stitch"][
                             "registration_precision"],
                         subpixel=ops_engine._stitch_subpixel(settings),
                         robust=ops_engine._stitch_robust(settings))
    origin = [min(p[k] for p in solved.placements.values()) for k in (0, 1)]
    assert {int(r.site): (r.y, r.x) for r in frame.itertuples()} == {
        s: (p[0] - origin[0], p[1] - origin[1]) for s, p in solved.placements.items()}
    assert report["stitch"]["anchored_on_other_cycle"] == []
    assert report["stitch"]["unplaced"] == {} and report["failed_fields"] == []
    assert report["failed_field_counts"] == {
        "stitch": {"attempted": FIELDS, "failed": 0, "share": 0.0}}


def test_a_field_smeared_in_the_reference_cycle_is_placed_and_decoded_on_another(
        plate, tmp_path, capsys):
    """Placed within a pixel of its tile in the anchor cycle, and its nuclei are called.

    Its tile in cycle 2 lies about 11 px from its tile in cycle 1; the place
    stored must be the one of cycle 2.
    """
    raw = plate.write(tmp_path / "raw", smeared={(LOST, 1)})
    result = _run(plate, raw, tmp_path / "out", ("stitch", "objects", "decode"),
                  ops_max_failed_field_share=0.0)
    report, frame = result["wells"]["A1"], _geometry(result)
    [one] = report["stitch"]["anchored_on_other_cycle"]
    assert (one["site"], one["cycle"], one["nuclear_cycle"]) == (LOST, 2, 2)
    assert one["neighbours"] == [2, 5] and one["spread_px"] < 1.5
    assert dict(zip(frame["site"], frame["anchor_cycle"])) == {
        s: 2 if s == LOST else 1 for s in range(FIELDS)}
    assert set(frame["cycle"]) == {1}
    errors = _errors(plate, frame, {LOST: 2})
    assert max(errors.values()) <= 1.0, errors
    assert _errors(plate, frame, {LOST: 1})[LOST] > 8
    assert report["failed_fields"] == [] and report["stitch"]["unplaced"] == {}
    assert {p: c["failed"] for p, c in report["failed_field_counts"].items()} == {
        "stitch": 0, "objects": 0, "decode": 0}
    calls = _called(plate, result, frame)
    own = _in_field(plate, LOST)
    # The smeared cycle is lost to the field, so a code that another one of the
    # library equals in cycles 2 to 4 cannot be called there.
    tails = [code[1:] for code in set(plate.codes)]
    clear = [i for i in own if tails.count(plate.codes[i][1:]) == 1]
    assert len(own) >= 3 and clear
    assert all(calls.get(i) in (None, plate.codes[i]) for i in own)
    assert [calls.get(i) for i in clear] == [plate.codes[i] for i in clear]
    assert "is anchored on cycle 2" in capsys.readouterr().out


def test_without_a_stain_in_the_other_cycles_the_bases_place_the_field(plate, tmp_path):
    """Cycle 1 alone has DAPI, as in Funk et al. 2022: the base channels give the place.

    The stain of cycle 1 is used where the field's own registration of cycle 1
    on the anchor cycle puts it. Here only its DAPI plane is damaged for the
    stitch, so that shift is known.
    """
    raw = plate.write(tmp_path / "raw", stained=(1,))
    path = os.path.join(raw, "c1", f"10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-{LOST}.tif")
    stack = tifffile.imread(path)
    stack[0] = _smear(stack[0])
    tifffile.imwrite(path, stack)
    result = _run(plate, raw, tmp_path / "out")
    [one] = result["wells"]["A1"]["stitch"]["anchored_on_other_cycle"]
    assert (one["cycle"], one["nuclear_cycle"]) == (2, 1)
    errors = _errors(plate, _geometry(result), {LOST: 2})
    assert max(errors.values()) <= 1.0, errors
    planted = np.subtract(plate.corner[(LOST, 1)], plate.corner[(LOST, 2)])
    assert np.abs(planted - (one["nuclear_dy"], one["nuclear_dx"])).max() <= 1


def test_a_smeared_stain_is_not_composed_at_a_place_it_cannot_give(plate, tmp_path):
    """Cycle 1, the one with DAPI, is smeared whole: placed on cycle 2, counted in ``objects``.

    The nuclei its neighbours image are still called from its own reads.
    """
    raw = plate.write(tmp_path / "raw", stained=(1,), smeared={(LOST, 1)})
    result = _run(plate, raw, tmp_path / "out", ("stitch", "objects", "decode"))
    report, frame = result["wells"]["A1"], _geometry(result)
    [one] = report["stitch"]["anchored_on_other_cycle"]
    assert (one["site"], one["cycle"], one["nuclear_cycle"]) == (LOST, 2, None)
    errors = _errors(plate, frame, {LOST: 2})
    assert max(errors.values()) <= 1.0, errors
    assert [(r["phase"], r["site"], r["kind"]) for r in report["failed_fields"]] == [
        ("objects", LOST, "no_nucleus_stain")]
    assert report["decode"]["fields_decoded"] == FIELDS
    assert not set(_called(plate, result, frame)) & set(_in_field(plate, LOST, 0))


def test_a_stain_shift_the_nearest_fields_do_not_share_is_not_used(plate, tmp_path):
    """The field's own registration of cycle 1 succeeds, 11 px from what its neighbours show.

    A smeared image registers like that, anywhere along its smear, so the stain
    is not composed there.
    """
    raw = plate.write(tmp_path / "raw", stained=(1,), off={(LOST, 1): (8, 8)})
    [one] = _run(plate, raw, tmp_path / "out")["wells"]["A1"]["stitch"][
        "anchored_on_other_cycle"]
    assert (one["site"], one["cycle"], one["nuclear_cycle"]) == (LOST, 2, None)


def test_the_stain_of_the_reference_cycle_is_composed_and_decoded_at_its_own_place(
        plate, tmp_path, monkeypatch):
    """With the stain in cycle 1 and the anchor on cycle 2, nuclei and reads still meet."""
    from spacr import ops_stitch

    raw = plate.write(tmp_path / "raw", stained=(1,))
    real = ops_stitch.stitch_well

    def refusing(tiles, *args, **kwargs):
        """The stitch with every edge of the field refused."""
        import dataclasses

        found = real(tiles, *args, **kwargs)
        edges = {pair: dataclasses.replace(edge, accepted=edge.accepted and LOST not in pair)
                 for pair, edge in found.edges.items()}
        return dataclasses.replace(found, edges=edges)

    monkeypatch.setattr(ops_stitch, "stitch_well", refusing)
    result = _run(plate, raw, tmp_path / "out", ("stitch", "objects", "decode"))
    frame = _geometry(result)
    row = frame[frame["site"] == LOST].iloc[0]
    assert (row["anchor_cycle"], row["nuclear_cycle"]) == (2, 1)
    assert (row["nuclear_dy"], row["nuclear_dx"]) != (0, 0)
    calls, own = _called(plate, result, frame), _in_field(plate, LOST)
    assert [calls.get(i) for i in own] == [plate.codes[i] for i in own]


def test_a_field_smeared_in_every_cycle_is_counted_in_every_phase(plate, tmp_path, capsys):
    """Reported with its reason, warned about at the end, and an error above the share."""
    raw = plate.write(tmp_path / "raw", smeared={(LOST, c) for c in CYCLE_SHIFT})
    phases = ("stitch", "objects", "decode")
    result = _run(plate, raw, tmp_path / "out", phases, ops_max_failed_field_share=0.1)
    report = result["wells"]["A1"]
    assert LOST not in set(_geometry(result)["site"])
    assert [(r["phase"], r["site"], r["kind"]) for r in report["failed_fields"]] == [
        (phase, LOST, "not_placed") for phase in phases]
    assert all("cycle 2, 3, 4: no overlap with a placed field was accepted" in r["reason"]
               for r in report["failed_fields"])
    for phase in phases:
        count = report["failed_field_counts"][phase]
        assert (count["failed"], count["total"]) == (1, FIELDS), (phase, count)
        assert report["field_coverage"][phase]["total"] == FIELDS
        assert report["field_coverage"][phase]["analysed"] == FIELDS - 1
    assert report["missing_fields"] == 1
    last = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line][-1]
    assert f"A1 stitch: 1 of {FIELDS}" in last and f"site {LOST}" in last
    with pytest.raises(ValueError, match=r"A1 stitch: 1 of 13 .* above ops_max_failed"):
        _run(plate, raw, tmp_path / "out", phases, ops_max_failed_field_share=0.01)
    [written] = (tmp_path / "out").rglob("ops_report.json")
    assert len(json.loads(written.read_text(encoding="utf-8"))["failed_fields"]) == 3


def test_the_report_compares_the_files_with_the_store_and_not_with_the_log(
        plate, tmp_path, monkeypatch):
    """A row that is lost without a word from the stitch is still counted."""
    raw = plate.write(tmp_path / "raw")
    real = ops_engine._store_geometry

    def losing(db, plate_, well, reference, places, *rest):
        """Store every place but one."""
        return real(db, plate_, well, reference,
                    {s: p for s, p in places.items() if s != LOST}, *rest)

    monkeypatch.setattr(ops_engine, "_store_geometry", losing)
    report = _run(plate, raw, tmp_path / "out")["wells"]["A1"]
    assert report["stitch"]["placed"] == FIELDS and report["stitch"]["unplaced"] == {}
    assert [(r["phase"], r["site"]) for r in report["failed_fields"]] == [("stitch", LOST)]


def test_a_field_repaired_in_a_later_run_leaves_the_report(plate, tmp_path):
    """The record, the anchor columns and the ledger entry go with the cause."""
    raw = tmp_path / "raw"
    plate.write(raw, smeared={(LOST, c) for c in CYCLE_SHIFT})
    assert _run(plate, str(raw), tmp_path / "out")["wells"]["A1"]["missing_fields"] == 1
    plate.write(raw, smeared={(LOST, 1)})
    result = _run(plate, str(raw), tmp_path / "out")
    assert set(_geometry(result)["anchor_cycle"]) == {1, 2}
    plate.write(raw)
    result = _run(plate, str(raw), tmp_path / "out")
    report, frame = result["wells"]["A1"], _geometry(result)
    assert report["failed_fields"] == [] and report["missing_fields"] == 0
    assert not ops_engine._geometry_anchors(frame) and len(frame) == FIELDS


def test_a_field_without_a_reference_tile_and_its_smeared_neighbour_are_placed(plate, tmp_path):
    """Two neighbours without a place, and a third field that only one of them reaches.

    Field 3 has no tile in cycle 1 and a smeared one in cycle 2; field 5 is
    smeared in cycle 1; field 4 is sharp in every cycle and touches field 5 only.
    """
    other, end = 5, 4
    assert plate.layout.neighbours(end) == {"down": other}
    raw = plate.write(tmp_path / "raw", smeared={(other, 1), (LOST, 2)}, absent={(LOST, 1)})
    result = _run(plate, raw, tmp_path / "out")
    cycles = {one["site"]: one["cycle"]
              for one in result["wells"]["A1"]["stitch"]["anchored_on_other_cycle"]}
    assert cycles == {other: 2, LOST: 3, end: 2}
    errors = _errors(plate, _geometry(result), cycles)
    assert max(errors.values()) <= 1.0, errors


def test_a_placement_file_keeps_the_anchor(plate, tmp_path):
    """A seeded run, from the file or the store, reads the field in its anchor cycle."""
    raw = plate.write(tmp_path / "raw", smeared={(LOST, 1)})
    first = _run(plate, raw, tmp_path / "first")
    seeds = (first["wells"]["A1"]["stitch"]["placement_seed_file"], first["db"])
    whole = _geometry(first)
    for number, seed in enumerate(seeds):
        again = _run(plate, raw, tmp_path / f"seeded{number}", ops_placement_seed=seed,
                     ops_placement_seed_check_pixels=True)
        assert _geometry(again).equals(whole)


def test_listed_fields_are_anchored_too(plate, tmp_path):
    """With ``ops_sites`` a smeared field joins its listed neighbours on another cycle."""
    listed = [2, LOST, 5, 6]
    raw = plate.write(tmp_path / "raw", smeared={(LOST, 1)})
    result = _run(plate, raw, tmp_path / "out", ops_sites=",".join(map(str, listed)))
    report = result["wells"]["A1"]["stitch"]
    assert [one["site"] for one in report["anchored_on_other_cycle"]] == [LOST]
    assert report["placement_sources"][str(LOST)] == "registered"
    errors = _errors(plate, _geometry(result), {LOST: report["anchored_on_other_cycle"][0]["cycle"]})
    assert max(errors.values()) <= 1.0, errors


def test_wells_with_and_without_an_anchor_share_the_table(tmp_path):
    """The anchor columns of one well read as empty in the other."""
    db = str(tmp_path / "measurements.db")
    anchor = {1: {"cycle": 3, "nuclear_cycle": None, "nuclear_dy": 0, "nuclear_dx": 0}}
    for well, anchors in (("A1", {}), ("A2", anchor), ("A3", {})):
        ops_engine._store_geometry(db, "p", well, 1, {0: (0.0, 0.0), 1: (5.0, 6.0)},
                                   (0.0, 0.0), (10, 10), anchors)
    found = {well: ops_engine._geometry_anchors(ops_engine._well_rows(db, "ops_geometry", "p", well))
             for well in ("A1", "A2", "A3")}
    assert found == {"A1": {}, "A2": anchor, "A3": {}}
    sources, places = ops_engine._nuclear_tiles(
        {1: {0: {"DAPI": "a.tif"}, 1: {"DAPI": "b.tif"}}}, 1, {0: (0.0, 0.0), 1: (5.0, 6.0)},
        found["A2"])
    assert sources[0] is not None and sources[1] is None and places[1] == (5.0, 6.0)
