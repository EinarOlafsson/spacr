"""Item 1212 lane 1: one reader of the phenotype file transforms, one apply step, the in-field warp.

``_ph_field_transforms`` reads ``ops_phenotype_registration`` (rows written by
hand here, in the contract's columns; lane 2 writes them for real) or, for
old stamps, the ``secondary_dy``/``secondary_dx`` columns. ``_ph_apply_transform``
is the one application: a whole-pixel translation is ``_ph_shift_plane``,
anything else an order-1 resample with a coverage mask. Checked: the old-stamp
form and values, the warp's geometry, windowed reads equal to whole reads,
the flat field applied before the warp, per-cell coverage, the transform
digest and its refusal, the OME-Zarr affine, schema row 1166, and that no
other module parses ``secondary_dy``/``secondary_dx`` into a
shift.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine, ops_store
from spacr.ops_store import read_table, write_table
from spacr.settings import DEFAULT_CHANGES, _fold_older_defaults

PLATE = "P_W"
TABLE = "ops_phenotype_registration"
THETA = 0.010
SHIFT = (-15.0, 18.5)
ROTATION = ((np.cos(THETA), -np.sin(THETA)), (np.sin(THETA), np.cos(THETA)))
NEW = {"ops_ph_register_files": "ncc", "ops_ph_secondary_channels": "AF750"}


@pytest.fixture
def registration_table(monkeypatch):
    """``ops_phenotype_registration`` as a store table, as lane 2 registers it."""
    if TABLE not in ops_store.OPS_TABLES:
        monkeypatch.setattr(ops_store, "OPS_TABLES", ops_store.OPS_TABLES + (TABLE,))


def _contract_row(site, token, dy, dx, m=((1.0, 0.0), (0.0, 1.0)), plate=PLATE, well="A1"):
    """One row of the contract table (interface file, 'Transform record')."""
    (m11, m12), (m21, m22) = m
    linear = int(((m11, m12), (m21, m22)) != ((1.0, 0.0), (0.0, 1.0)))
    return {"plate": plate, "well": well, "site": int(site), "token": token,
            "target_token": "DAPI-GFP", "source": "A594", "target": "DAPI",
            "route": "direct", "method": "pc", "raw_dy": float(dy), "raw_dx": float(dx),
            "dy": float(dy), "dx": float(dx), "m11": float(m11), "m12": float(m12),
            "m21": float(m21), "m22": float(m22), "linear_applied": linear,
            "gradient_px": 0.0, "ncc_before": np.float32(0.2), "ncc_after": np.float32(0.97),
            "ncc_applied": np.float32(0.97), "fallback": 0, "fit_dy": float(dy),
            "fit_dx": float(dx), "fit_residual": 0.0, "rule": "ncc>=0.8"}


def _placed(db, sites=(0, 1), shifts=None):
    frame = pd.DataFrame([{"plate": PLATE, "well": "A1", "site": s, "centre_y": 100.0 * s,
                           "centre_x": 0.0, "sbs_site": 0, "is_anchor": int(s == 0)}
                          for s in sites])
    frame = ops_engine._ph_transform_columns(frame, 1.0, 0.0, (64, 64))
    if shifts is not None:
        frame["secondary_dy"] = [shifts[s][0] for s in sites]
        frame["secondary_dx"] = [shifts[s][1] for s in sites]
    write_table(db, "ops_phenotype", frame)


def _plane(shape=(64, 80), seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4000, shape).astype(np.uint16)


def _affine():
    return ops_engine._ph_transform_record(SHIFT[0], SHIFT[1], ROTATION, 1, method="pc",
                                           channels=["AF750"], stamp="table")


def test_a_whole_pixel_translation_is_the_shift_of_before():
    plane = _plane()
    transform = ops_engine._ph_transform_record(3, -2, channels=["AF750"])
    moved, covered = ops_engine._ph_apply_transform(plane, transform, coverage=True)
    assert moved.dtype == np.uint16
    np.testing.assert_array_equal(moved, ops_engine._ph_shift_plane(plane, 3, -2))
    expected = np.zeros(plane.shape, bool)
    expected[3:, :-2] = True
    np.testing.assert_array_equal(covered, expected)
    table = ops_engine._ph_transform_record(3.0, -2.0, None, 1, stamp="table")
    np.testing.assert_array_equal(ops_engine._ph_apply_transform(plane, table),
                                  ops_engine._ph_shift_plane(plane, 3, -2))


def test_the_warp_samples_the_moving_plane_where_the_transform_says():
    yy, xx = np.mgrid[:64, :80].astype(np.float64)
    plane = (3.0 * yy + 2.0 * xx + 7.0).astype(np.float32)
    transform = _affine()
    moved, covered = ops_engine._ph_apply_transform(plane, transform, coverage=True)
    assert moved.dtype == np.float32
    sample_y, sample_x = ops_engine._ph_samples(transform, plane.shape, np.arange(64),
                                                np.arange(80))
    expected = (3.0 * sample_y + 2.0 * sample_x + 7.0).astype(np.float32)
    np.testing.assert_allclose(moved[covered], expected[covered], rtol=0, atol=1e-3)
    assert (moved[~covered] == 0).all()
    assert 0 < covered.sum() < covered.size
    centre = ((64 - 1) / 2.0, (80 - 1) / 2.0)
    sy, sx = ops_engine._ph_samples(transform, plane.shape, np.array([31]), np.array([39]))
    np.testing.assert_allclose([sy[0, 0], sx[0, 0]],
                               np.array(ROTATION) @ (np.array([31, 39]) - centre)
                               + centre - np.array(SHIFT))


@pytest.mark.parametrize("window", [(0, 64, 0, 80), (10, 30, 5, 70), (0, 7, 60, 80),
                                    (50, 64, 0, 13), (20, 21, 33, 34)])
def test_a_window_of_the_warp_equals_that_part_of_the_whole_warp(window):
    plane = _plane(seed=3)
    transform = _affine()
    whole, covered = ops_engine._ph_apply_transform(plane, transform, coverage=True)
    found = ops_engine._ph_source_window(transform, plane.shape, window)
    y0, y1, x0, x1 = window
    if found is None:
        assert not whole[y0:y1, x0:x1].any()
        return
    sy0, sy1, sx0, sx1 = found
    part, part_covered = ops_engine._ph_warp_window(
        plane[sy0:sy1, sx0:sx1], transform, plane.shape, window, origin=(sy0, sx0),
        coverage=True)
    assert part.tobytes() == whole[y0:y1, x0:x1].tobytes()
    np.testing.assert_array_equal(part_covered, covered[y0:y1, x0:x1])


def _store_well(tmp_path):
    """Two acquisitions of one site as tiles and in ``fov.ome.zarr``: ``(files, store, name)``."""
    first, second = _plane((64, 80), 1), _plane((64, 80), 2)
    a = tmp_path / "20X_x_A1_DAPI-GFP_Site-0.tif"
    b = tmp_path / "20X_x_A1_A594-AF750_Site-0.tif"
    tifffile.imwrite(a, np.stack([first, first // 2]))
    tifffile.imwrite(b, np.stack([second, second // 3]))
    files = {"DAPI-GFP": str(a), "A594-AF750": str(b)}
    report = ops_engine._ph_store_fields(str(tmp_path / "run"), PLATE, "A1", {0: files},
                                         ("DAPI", "GFP", "A594", "AF750"),
                                         {0: {"channels": ["A594", "AF750"], "dy": 0, "dx": 0}})
    return files, report["store"], report["fields"][0]


def _new_spec(files, transform):
    return ops_engine._ph_read_spec({"A594-AF750": transform}, ["A594", "AF750"], files)


def test_windowed_store_reads_equal_whole_reads_after_the_warp(tmp_path):
    files, store, name = _store_well(tmp_path)
    channels = ("DAPI", "GFP", "A594", "AF750")
    spec = _new_spec(files, _affine())
    tiles = ops_engine._ph_read_field(files, channels, [], spec)
    whole, shape = ops_engine._ph_stored_field({"store": store, "name": name}, channels,
                                               spec, [])
    assert shape == (64, 80)
    assert whole.tobytes() == tiles.tobytes()
    for window in ((0, 64, 0, 80), (5, 40, 9, 61), (0, 16, 64, 80), (48, 64, 0, 16)):
        y0, y1, x0, x1 = window
        part, _shape = ops_engine._ph_stored_field({"store": store, "name": name}, channels,
                                                   spec, [], window=window)
        assert part.tobytes() == whole[y0:y1, x0:x1].tobytes(), window
    assert not np.array_equal(whole[..., 3], tiles[..., 3] * 0)
    plain = ops_engine._ph_read_field(files, channels, [], None)
    np.testing.assert_array_equal(whole[..., :2], plain[..., :2])


def test_a_channel_takes_the_transform_of_the_file_it_is_read_from():
    files = {"DAPI-GFP": "a.tif", "A594": "b.tif", "A594-AF750": "c.tif"}
    within = ops_engine._ph_transform_record(-13.0, 0.0, None, 1, stamp="table")
    cross = _affine()
    spec = ops_engine._ph_read_spec({"A594": within, "A594-AF750": cross}, ["AF750"], files)
    assert spec["by_channel"] == {"A594": within, "AF750": cross}
    assert ops_engine._ph_channel_map(spec) == spec["by_channel"]
    assert ops_engine._ph_flat_first(spec)
    old = {"channels": ["AF750"], "dy": 2, "dx": -1}
    moves = ops_engine._ph_channel_map(old)
    assert list(moves) == ["AF750"] and (moves["AF750"]["dy"], moves["AF750"]["dx"]) == (2, -1)
    assert not ops_engine._ph_flat_first(old)
    assert ops_engine._ph_with_flat(old, "/flat", ["AF750"], ["AF750"]) == (old, False)


def test_the_reader_returns_the_old_form_for_old_stamps(tmp_path, registration_table):
    db = str(tmp_path / "measurements.db")
    _placed(db, shifts={0: (2, -3), 1: (0, 5)})
    write_table(db, TABLE, pd.DataFrame([_contract_row(0, "AF750", 1.5, 2.25, ROTATION)]))
    old = {"ops_ph_secondary_channels": "AF750", "ops_ph_register_files": "none"}
    transforms = ops_engine._ph_field_transforms(db, PLATE, "A1", old)
    assert transforms[0]["AF750"]["dy"] == 2 and transforms[0]["AF750"]["dx"] == -3
    assert transforms[0]["AF750"]["order"] == 0
    assert ops_engine._ph_is_identity_m(transforms[0]["AF750"]["m"])
    reads = ops_engine._ph_field_reads(db, PLATE, "A1", old)
    assert reads == {0: {"channels": ["AF750"], "dy": 2, "dx": -3},
                     1: {"channels": ["AF750"], "dy": 0, "dx": 5}}
    assert ops_engine._ph_secondary_by_site(db, PLATE, "A1", old) == reads
    assert ops_engine._ph_reads_warp(reads, old) is None
    assert ops_engine._ph_field_reads(db, PLATE, "A1", {"ops_ph_register_files": "none"}) == {}


def test_the_reader_returns_the_table_transforms_for_new_stamps(tmp_path, registration_table):
    db = str(tmp_path / "measurements.db")
    _placed(db, shifts={0: (2, -3), 1: (0, 5)})
    write_table(db, TABLE, pd.DataFrame([_contract_row(0, "A594-AF750", 1.5, 2.25, ROTATION),
                                         _contract_row(1, "A594-AF750", -4.0, 0.0)]))
    transforms = ops_engine._ph_field_transforms(db, PLATE, "A1", NEW)
    first = transforms[0]["A594-AF750"]
    assert (first["dy"], first["dx"], first["order"], first["stamp"]) == (1.5, 2.25, 1, "table")
    np.testing.assert_allclose(first["m"], ROTATION)
    assert first["channels"] == ["A594", "AF750"]
    reads = ops_engine._ph_field_reads(db, PLATE, "A1", NEW)
    assert set(reads) == {0, 1} and reads[0]["by_channel"] == {"AF750": first}
    assert ops_engine._ph_reads_warp(reads, NEW) == {"mode": "affine", "order": 1}
    options = ops_engine._ph_measure_options(NEW, True, ops_engine._ph_reads_warp(reads, NEW))
    assert options["warp"] == {"mode": "affine", "order": 1}
    assert "warp" not in ops_engine._ph_measure_options(NEW, True)
    rounded = ops_engine._ph_field_transforms(
        db, PLATE, "A1", dict(NEW, ops_ph_secondary_warp="translation"))[0]["A594-AF750"]
    assert (rounded["dy"], rounded["dx"], rounded["order"]) == (2.0, 2.0, 0)
    assert ops_engine._ph_is_identity_m(rounded["m"])
    by_site = ops_engine._ph_secondary_by_site(db, PLATE, "A1", NEW)
    assert by_site[0] == {"channels": ["AF750"], "dy": 2, "dx": 2}
    other = str(tmp_path / "other.db")
    _placed(other, shifts={0: (2, -3), 1: (0, 5)})
    assert ops_engine._ph_field_reads(other, PLATE, "A1", NEW)[0] == {
        "channels": ["AF750"], "dy": 2, "dx": -3}


def test_a_non_finite_table_transform_is_refused(tmp_path, registration_table):
    db = str(tmp_path / "measurements.db")
    _placed(db)
    write_table(db, TABLE, pd.DataFrame([_contract_row(0, "A594-AF750", np.nan, 0.0)]))
    with pytest.raises(ValueError, match="non-finite transform.*site 0"):
        ops_engine._ph_field_transforms(db, PLATE, "A1", NEW)


def test_the_flat_field_is_applied_before_the_warp(monkeypatch):
    plane = _plane((64, 80), 5)
    yy, xx = np.mgrid[:64, :80]
    flat = (0.6 + 0.4 * np.exp(-((yy - 20) ** 2 + (xx - 60) ** 2) / 800.0)).astype(np.float32)
    flats = {"DAPI": np.ones_like(flat), "AF750": flat}
    monkeypatch.setattr(ops_engine, "_ph_flat_planes",
                        lambda folder, channels, shape: (flats, {"DAPI": 0.0, "AF750": 100.0}, None))
    transform = _affine()
    spec = ops_engine._ph_read_spec({"AF750": transform}, ["AF750"])
    spec, applied = ops_engine._ph_with_flat(spec, "/maps", ["DAPI", "AF750"], ["DAPI", "AF750"])
    assert applied
    stack = ops_engine._ph_projected([plane, plane], ["DAPI", "AF750"], spec)
    corrected = ops_engine._ph_correct_plane(plane, flat, 100.0, "AF750")
    np.testing.assert_array_equal(stack[..., 1], ops_engine._ph_apply_transform(corrected, transform))
    late = ops_engine._ph_correct_plane(ops_engine._ph_apply_transform(plane, transform),
                                        flat, 100.0, "AF750")
    assert not np.allclose(stack[..., 1], late)


def test_every_cell_gets_its_covered_fraction_and_none_is_dropped():
    transform = ops_engine._ph_transform_record(0, 10, channels=["AF750"])
    spec = {"channels": ["AF750"], "dy": 0, "dx": 10}
    covered = ops_engine._ph_field_coverage(spec, ["DAPI", "AF750"], (20, 30))
    np.testing.assert_array_equal(covered, ops_engine._ph_apply_transform(
        np.zeros((20, 30)), transform, coverage=True)[1])
    cells = np.zeros((20, 30), np.int32)
    cells[2:6, 0:4] = 1
    cells[2:6, 8:12] = 2
    cells[10:14, 20:24] = 3
    table = pd.DataFrame({"label": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0]})
    out = ops_engine._ph_coverage_columns(table, cells, covered)
    assert out["label"].tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(out["secondary_coverage"], [0.0, 0.5, 1.0, 1.0])
    assert out["secondary_coverage"].dtype == np.float32
    assert out["secondary_partial"].tolist() == [1, 1, 0, 0]
    assert ops_engine._ph_field_coverage(None, ["DAPI"], (20, 30)) is None
    plain = ops_engine._ph_coverage_columns(table, cells, None)
    assert (plain["secondary_coverage"] == 1).all() and (plain["secondary_partial"] == 0).all()


def test_the_transform_digest_is_stable_and_the_measurement_refuses_a_mismatch(tmp_path):
    old = {"channels": ["AF750"], "dy": 2, "dx": -3}
    same = {"channels": ["AF750"], "dy": 2, "dx": -3}
    assert ops_engine._ph_transform_digest(old) == ops_engine._ph_transform_digest(same)
    assert ops_engine._ph_transform_digest(None) is None
    new = ops_engine._ph_read_spec({"A594-AF750": _affine()}, ["AF750"])
    nudged = ops_engine._ph_read_spec({"A594-AF750": dict(_affine(), dy=SHIFT[0] + 1e-6)},
                                      ["AF750"])
    assert ops_engine._ph_transform_digest(new) == ops_engine._ph_transform_digest(nudged)
    moved = ops_engine._ph_read_spec({"A594-AF750": dict(_affine(), dy=SHIFT[0] + 0.5)},
                                     ["AF750"])
    assert ops_engine._ph_transform_digest(new) != ops_engine._ph_transform_digest(moved)
    masks = tmp_path / "A1" / "phenotype_masks"
    masks.mkdir(parents=True)
    ops_engine._ph_digest_record(str(masks), {0: new, 1: old, 2: None})
    recorded = json.loads((masks / "registration_digest.json").read_text())
    # Item 1325: field 2, read without transforms, records 'none' rather than
    # nothing, so measuring it under a registration is caught. Field 3 has no
    # entry at all, which is masks from before that item and is still measured.
    assert sorted(recorded) == ["0", "1", "2"]
    assert recorded["2"] == ops_engine._PH_NO_TRANSFORMS
    ops_engine._ph_digest_check(str(masks), "A1", {0: new, 1: old, 2: None, 3: old})
    with pytest.raises(ValueError) as caught:
        ops_engine._ph_digest_check(str(masks), "A1", {0: moved})
    text = str(caught.value)
    assert recorded["0"] in text and ops_engine._ph_transform_digest(moved) in text
    assert "run ph_segment" in text and "field 0" in text
    with pytest.raises(ValueError, match="digest none"):
        ops_engine._ph_digest_check(str(masks), "A1", {1: None})


def test_ph_measure_refuses_masks_segmented_with_other_shifts(tmp_path, monkeypatch):
    from tests import test_ops_phenotype_run_v2 as v2

    monkeypatch.setattr(ops_engine, "_cellpose_model",
                        lambda settings, gpu, key="cellpose_model":
                        v2._ThresholdModel(grow=0 if "nucleus" in key else 5))
    v2._write_tiles(tmp_path / "tiles")
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    frame = v2._placed(db)
    frame["secondary_dy"] = [2, -1]
    frame["secondary_dx"] = [-3, 4]
    write_table(db, "ops_phenotype", frame)
    extra = {"ops_ph_secondary_channels": "AF750"}
    v2._run(tmp_path, ("ph_segment",), **extra)
    digests = json.loads((run / "A1" / "phenotype_masks" / "registration_digest.json").read_text())
    assert sorted(digests) == ["0", "1"]
    frame["secondary_dy"] = [5, -1]
    write_table(db, "ops_phenotype", frame)
    with pytest.raises(ValueError, match="field 0: the masks were segmented"):
        v2._run(tmp_path, ("ph_measure",), **extra)
    frame["secondary_dy"] = [2, -1]
    write_table(db, "ops_phenotype", frame)
    v2._run(tmp_path, ("ph_measure",), **extra)
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(run), "A1"))
    assert len(cells) and "secondary_coverage" not in cells.columns


def test_the_ome_zarr_secondary_system_is_an_affine_for_a_warp():
    from spacr.ome_zarr import transformation_matrix
    from spacr.ome_zarr_registration import registration_metadata

    transform = _affine()
    record = {"secondary_dy": SHIFT[0], "secondary_dx": SHIFT[1], "field_height": 64,
              "field_width": 80, **{f"secondary_m{i}{j}": ROTATION[i - 1][j - 1]
                                    for i in (1, 2) for j in (1, 2)}}
    found = registration_metadata(record, axes=("y", "x"))["coordinate_transformations"]
    assert [t["type"] for t in found] == ["affine"]
    matrix = transformation_matrix(found[0], 2)
    for pixel in ((0, 0), (31, 39), (63, 79)):
        sy, sx = ops_engine._ph_samples(transform, (64, 80), np.array([pixel[0]]),
                                        np.array([pixel[1]]))
        np.testing.assert_allclose(matrix @ [sy[0, 0], sx[0, 0], 1.0], [*pixel, 1.0],
                                   atol=1e-9)
    identity = dict(record, secondary_m11=1.0, secondary_m12=0.0, secondary_m21=0.0,
                    secondary_m22=1.0)
    found = registration_metadata(identity, axes=("y", "x"))["coordinate_transformations"]
    assert [t["type"] for t in found] == ["translation"]
    columns = ops_engine._ph_secondary_columns(
        ops_engine._ph_read_spec({"A594-AF750": transform}, ["AF750"]))
    assert columns["secondary_m12"] == pytest.approx(ROTATION[0][1])
    assert ops_engine._ph_secondary_columns({"channels": ["AF750"], "dy": 1, "dx": 2}) == {}


def test_schema_1166_keeps_the_translation_for_older_files():
    assert DEFAULT_CHANGES[1166] == {"ops_ph_secondary_warp": "translation"}
    folded = {}
    _fold_older_defaults(folded, 1165)
    assert folded["ops_ph_secondary_warp"] == "translation"
    current = {}
    _fold_older_defaults(current, 1166)
    assert "ops_ph_secondary_warp" not in current
    assert ops_engine._ph_secondary_warp({}) == ("affine", 1)
    assert ops_engine._ph_secondary_warp({"ops_ph_secondary_warp": "translation"})[0] == "translation"
    with pytest.raises(ValueError, match="ops_ph_secondary_warp must be"):
        ops_engine._ph_secondary_warp({"ops_ph_secondary_warp": "spline"})
    with pytest.raises(ValueError, match="ops_ph_secondary_warp_order"):
        ops_engine._ph_secondary_warp({"ops_ph_secondary_warp_order": 3})


#: Functions allowed to read the ``secondary_dy``/``secondary_dx`` columns:
#: the one parser of the stored columns, the estimator and the writer that
#: write them, the record of the warp for OME-Zarr and the OME-Zarr metadata
#: itself.
_SECONDARY_COLUMN_FUNCTIONS = {
    ("ops_engine.py", "_ph_stored_shifts"), ("ops_engine.py", "_ph_secondary_shifts"),
    ("ops_engine.py", "_ph_store_secondary"),
    ("ops_engine.py", "_ph_secondary_columns"),
    ("ome_zarr_registration.py", "registration_metadata")}

#: Functions allowed to turn a read spec's ``dy``/``dx`` into a transform.
_SPEC_SHIFT_FUNCTIONS = {"_ph_channel_map", "_ph_transform_digest"}


def _innermost(path):
    """``function name -> nodes`` of the function that directly holds each node."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = {}

    def visit(node, name):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else name
            owner[child] = inner
            visit(child, inner)

    visit(tree, None)
    return owner


def test_one_implementation_parses_the_second_acquisition_shift():
    root = Path(ops_engine.__file__).resolve().parent
    readers, shifters, spec_readers = set(), set(), set()
    for path in sorted(root.rglob("*.py")):
        owner = _innermost(path)
        for node, name in owner.items():
            if isinstance(node, ast.Constant) and node.value in ("secondary_dy", "secondary_dx"):
                readers.add((path.name, name))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "_ph_shift_plane"):
                shifters.add((path.name, name))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "secondary" and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value in ("dy", "dx")):
                spec_readers.add((path.name, name))
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id == "secondary" and isinstance(node.slice, ast.Constant)
                    and node.slice.value in ("dy", "dx")):
                spec_readers.add((path.name, name))
    readers -= {("store_columns.py", None)}  # the declaration of the columns, no reader (item 1297)
    assert readers <= _SECONDARY_COLUMN_FUNCTIONS, readers - _SECONDARY_COLUMN_FUNCTIONS
    assert shifters == {("ops_engine.py", "_ph_apply_transform")}, shifters
    assert {name for _file, name in spec_readers} <= _SPEC_SHIFT_FUNCTIONS, spec_readers
    assert all(file == "ops_engine.py" for file, _name in spec_readers)


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
