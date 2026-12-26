"""Item 1271: reads are kept wherever every sequencing cycle and channel has pixels."""
import numpy as np
import pytest
import tifffile
from scipy import ndimage

SIZE, PAD, CYCLES = 320, 40, tuple(range(1, 8))
#: Whole-pixel (dy, dx) of the planes: cycle 2 and its channel 3 add up, cycle 3 and
#: its channel 2 cancel, cycles 4 and 5 point the other two ways.
CYCLE_SHIFTS = {1: (0, 0), 2: (9, 0), 3: (0, 6), 4: (-4, 0), 5: (0, -11), 6: (3, 2), 7: (0, 0)}
CHANNEL_SHIFTS = {2: {3: (13, 0)}, 3: {2: (0, -6)}}


def _total(cycle, channel):
    own = CHANNEL_SHIFTS.get(cycle, {}).get(channel, (0, 0))
    return tuple(np.add(CYCLE_SHIFTS[cycle], own))


def _truth():
    """The box every plane fills, from the shifts by hand: rows 22 to -4, columns 6 to -11."""
    totals = np.array([_total(c, k) for c in CYCLES for k in range(4)])
    return (max(0, totals[:, 0].max()), SIZE + min(0, totals[:, 0].min()),
            max(0, totals[:, 1].max()), SIZE + min(0, totals[:, 1].min()))


def _scene(rng, extra, inset):
    """Reads on a loose lattice plus ``extra``, over a cell background all planes share.

    ``inset`` is how far inside the field the lattice starts; negative goes past its edge.
    """
    side = SIZE + 2 * PAD
    grid = np.array([(y, x) for y in range(inset, SIZE - inset, 18) for x in range(inset, SIZE - inset, 18)])
    grid = grid + rng.integers(-5, 6, grid.shape)
    spots = np.concatenate([grid, extra]) if len(extra) else grid
    letters = rng.integers(0, 4, (len(spots), len(CYCLES)))
    letters[:, 1] = (letters[:, 0] + 1 + letters[:, 1] % 3) % 4
    background = ndimage.gaussian_filter(rng.normal(size=(side, side)), 6)
    background = 2500 + 1500 * background / np.abs(background).max()
    return spots, letters, background


def _field(folder, extra=(), seed=0, inset=44):
    rng = np.random.default_rng(seed)
    spots, letters, background = _scene(rng, np.asarray(extra).reshape(-1, 2).astype(int), inset)
    planes = {}
    for i, cycle in enumerate(CYCLES):
        planes[cycle] = []
        for k in range(4):
            image = np.zeros_like(background)
            mine = spots[letters[:, i] == k] + PAD
            image[mine[:, 0], mine[:, 1]] = 1.0
            image = background + 25000 * ndimage.gaussian_filter(image, 1.0)
            dy, dx = _total(cycle, k)
            crop = image[PAD + dy:PAD + dy + SIZE, PAD + dx:PAD + dx + SIZE]
            path = folder / f"c{cycle}_{k}.tif"
            tifffile.imwrite(path, (crop + rng.normal(0, 3, crop.shape)).clip(0).astype(np.uint16))
            planes[cycle].append((str(path), None))
    return planes, spots, ["".join("GTAC"[v] for v in row) for row in letters]


def _decode(planes, mode, registration=None, channel_mode="spots"):
    from spacr.ops_engine import _decode_field

    result = _decode_field({
        "site": 0, "planes": planes, "cycles": list(CYCLES), "reference": 1,
        "centroids": np.array([[SIZE / 2, SIZE / 2]]), "areas": np.array([4.0 * SIZE ** 2]),
        "ids": np.array([1]), "owned": np.array([True]), "store_reads": True,
        "threshold": 100.0, "edge_margin": mode, "channel_mode": channel_mode,
        "registration": {"backend": "cpu", **(registration or {})}})
    assert result["kept"] == list(CYCLES)
    return {tuple(p): c for p, c in zip(result["peaks"].astype(int).tolist(), result["calls"])}


def _limits():
    from spacr.ops_sbs import _read_reach

    y0, y1, x0, x1 = _truth()
    reach = _read_reach()
    return y0 + reach, y1 - reach, x0 + reach, x1 - reach


def test_reach_follows_the_filters(monkeypatch):
    from spacr import ops_sbs

    assert ops_sbs._read_reach() == 6
    assert ops_sbs._read_reach(2.0) == 10
    monkeypatch.setattr(ops_sbs, "_SPOT_MINIMUM_SIZE", 9)
    assert ops_sbs._read_reach() == 8


def test_reads_are_found_up_to_the_limit_on_every_side(tmp_path):
    top, bottom, left, right = _limits()
    assert (top, bottom, left, right) == (28, SIZE - 10, 12, SIZE - 17)
    along = range(60, 260, 40)
    kept = [(top, x) for x in along] + [(bottom - 1, x) for x in along] \
        + [(y, left) for y in along] + [(y, right - 1) for y in along]
    lost = [(top - 1, x + 20) for x in along] + [(bottom, x + 20) for x in along] \
        + [(y + 20, left - 1) for y in along] + [(y + 20, right) for y in along]
    planes, spots, barcodes = _field(tmp_path, kept + lost)
    truth = dict(zip(map(tuple, spots.tolist()), barcodes))
    found = _decode(planes, "valid_pixels")
    assert {p for p in found if p not in truth} == set()
    assert all(found.get(p) == truth[p] for p in kept)
    assert not set(found) & set(lost)
    assert all(top <= y < bottom and left <= x < right for y, x in found)
    old = _decode(planes, "largest_shift")
    assert not {p for p in kept if p in old and (p[0] == bottom - 1 or p[1] == left)}
    assert set(old) <= set(found) | {p for p in old if not (
        top <= p[0] < bottom and left <= p[1] < right)}


@pytest.mark.parametrize("subpixel,interpolation", [("off", "linear"), ("per_plane", "linear"),
                                                    ("per_plane", "cubic")])
@pytest.mark.parametrize("channel_mode", ["background", "spots"])
def test_plane_boxes_hold_the_filled_pixels(tmp_path, channel_mode, subpixel, interpolation):
    from spacr.ops_cycles import align_field

    planes, _spots, _barcodes = _field(tmp_path)
    ones = {c: [tifffile.imread(path).astype(np.float32) + 500 for path, _ in p]
            for c, p in planes.items()}
    field = align_field(ones, reference=1, gpu=False, backend="cpu", channel_mode=channel_mode,
                        subpixel=subpixel, interpolation=interpolation)
    assert field.kept == CYCLES
    for i, cycle in enumerate(CYCLES):
        for k in range(4):
            y0, y1, x0, x1 = field.plane_boxes[i][k]
            filled = np.zeros((SIZE, SIZE), bool)
            filled[y0:y1, x0:x1] = True
            assert (field.stack[i, k][filled] > 400).all()
            if subpixel == "off":
                assert (field.stack[i, k][~filled] == 0).all()
            if subpixel == "off" and channel_mode == "spots":
                assert np.add(field.cycle_shifts[cycle], field.channel_shifts[cycle][k]).tolist() \
                    == list(_total(cycle, k))


def test_two_moves_that_cancel_leave_the_pushed_out_rows_empty():
    from spacr.ops_cycles import _filled_box, _translate

    plane = _translate(_translate(np.ones((30, 30)), 0, -6), 0, 6)
    y0, y1, x0, x1 = _filled_box((30, 30), (0, -6), (0, 6))
    assert (y0, y1, x0, x1) == (0, 30, 6, 30)
    assert (plane[y0:y1, x0:x1] == 1).all() and plane.sum() == (y1 - y0) * (x1 - x0)
    assert _filled_box((30, 30), (0, 0)) == (0, 30, 0, 30)
    assert _filled_box((30, 30), (2.25, -1.5)) == (3, 30, 0, 28)
    assert _filled_box((30, 30), (31, 0))[0] >= _filled_box((30, 30), (31, 0))[1]


def test_no_read_comes_from_the_zero_filled_side(tmp_path):
    """Reads lie over the whole field and past it: one shared width calls wrong bases at the
    empty rows of the plane whose shifts add up, the box of the filled pixels does not."""
    from spacr.ops_cycles import align_field
    from spacr.ops_engine import _read_region

    planes, spots, barcodes = _field(tmp_path, seed=4, inset=-30)
    truth = dict(zip(map(tuple, spots.tolist()), barcodes))
    top, bottom, left, right = _limits()
    found = _decode(planes, "valid_pixels")
    assert found == {p: c for p, c in truth.items()
                     if top <= p[0] < bottom and left <= p[1] < right}
    old = _decode(planes, "largest_shift")
    assert any(truth.get(p) != c for p, c in old.items())
    field = align_field({c: [tifffile.imread(path) for path, _ in p] for c, p in planes.items()},
                        reference=1, gpu=False, backend="cpu", channel_mode="spots")
    box = _read_region(field, (SIZE, SIZE), "valid_pixels")
    assert box == (top, bottom, left, right)
    assert (field.stack[:, :, box[0] - 6:box[1] + 6, box[2] - 6:box[3] + 6] > 0).all()
    old_box = _read_region(field, (SIZE, SIZE), "largest_shift")
    assert old_box == (18, SIZE - 18, 18, SIZE - 18)
    assert (field.stack[:, :, 18:22, 60:-60] == 0).any()


def test_the_box_covers_a_cycle_and_a_channel_shift_that_add_up():
    """Finding F4 of item 1249: the largest single shift leaves empty pixels inside."""
    from types import SimpleNamespace

    from spacr.ops_cycles import _filled_box, _translate
    from spacr.ops_engine import _read_edge_margin, _read_region

    cycles, channels = {1: (0, 0), 2: (20, 0)}, {1: ((0, 0),), 2: ((0, 0), (14, 0))}
    assert _read_edge_margin(cycles, channels) == 25
    assert _read_edge_margin({}, {}) == 5
    field = SimpleNamespace(cycle_shifts=cycles, channel_shifts=channels, plane_boxes=tuple(
        tuple(_filled_box((100, 100), own, cycles[c]) for own in channels[c]) for c in cycles))
    plane = _translate(_translate(np.ones((100, 100)), 14, 0), 20, 0)
    y0, y1, x0, x1 = _read_region(field, (100, 100), "largest_shift")
    assert (plane[y0:y1, x0:x1] == 0).any()
    box = _read_region(field, (100, 100), "valid_pixels")
    assert box == (40, 94, 6, 94)
    assert (plane[box[0] - 6:box[1] + 6, box[2] - 6:box[3] + 6] == 1).all()
    with pytest.raises(ValueError, match="ops_read_edge_margin"):
        _read_region(field, (100, 100), "plane_shift")


def test_new_runs_take_the_filled_pixels_and_old_stamps_the_old_border():
    from spacr import settings as S
    from spacr.ops_engine import _edge_margin_setting
    from spacr.ops_live import _decode_options
    from spacr.ops_settings import OPS_DEFAULTS, ops_defaults
    from spacr.settings_spec import convert_settings_dict_for_gui

    assert OPS_DEFAULTS["ops_read_edge_margin"] == "valid_pixels" == _edge_margin_setting({})
    assert S.DEFAULT_CHANGES[1271] == {"ops_read_edge_margin": "largest_shift"}
    assert _edge_margin_setting(ops_defaults({"plate": "P1"})) == "valid_pixels"
    old, new = {"plate": "P1"}, {"plate": "P1"}
    S._fold_older_defaults(old, 1184)
    S._fold_older_defaults(new, S.SETTINGS_SCHEMA_VERSION)
    assert _edge_margin_setting(old) == "largest_shift"
    assert "ops_read_edge_margin" not in new
    chosen = {"plate": "P1", "ops_read_edge_margin": "valid_pixels"}
    S._fold_older_defaults(chosen, 1184)
    assert _edge_margin_setting(chosen) == "valid_pixels"
    library = ["ACGTACGTACG", "TTGCAAGCTTG"]
    assert _decode_options(old, library)["task"]["edge_margin"] == "largest_shift"
    assert _decode_options({}, library)["task"]["edge_margin"] == "valid_pixels"
    with pytest.raises(ValueError, match="ops_read_edge_margin"):
        _edge_margin_setting({"ops_read_edge_margin": "plane_shift"})
    choice = convert_settings_dict_for_gui({"ops_read_edge_margin": "valid_pixels"})
    assert choice["ops_read_edge_margin"][1] == ["valid_pixels", "largest_shift"]


@pytest.mark.parametrize("stamp,expected", [(None, "largest_shift"), (958, "largest_shift"),
                                            (1183, "largest_shift"), (1184, "largest_shift"),
                                            (1271, "valid_pixels")])
def test_a_saved_file_resolves_by_its_stamp(tmp_path, stamp, expected):
    """958 is the stamp of the Funk settings, 1183 the one of the PERISCOPE re-run."""
    import json

    from spacr import cli
    from spacr.ops_engine import _edge_margin_setting
    from spacr.settings import SETTINGS_VERSION_KEY

    saved = {"plate": "20200202_6W-LaC024A", "ops_channel_registration": "spots",
             "ops_decode_preset": "rule_a_s2", "ops_replay_old_settings": True}
    if stamp is not None:
        saved[SETTINGS_VERSION_KEY] = stamp
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    resolved = cli.resolve_settings(cli.resolve_module("ops"), str(path))
    assert _edge_margin_setting(resolved) == expected
