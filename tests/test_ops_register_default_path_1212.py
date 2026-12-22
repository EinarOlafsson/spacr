"""Item 1212: the default file registration runs end to end through ph_segment and ph_measure.

A synthetic two-field well laid out as Funk plate B: the first acquisition
holds a DAPI-GFP stack and an A594 file, the A594 file offset from the stack
by a known within-set shift; the second acquisition (``register_on`` A594)
holds an A594 file and an AF750 file, both offset by a known cross-set
shift. With ``ops_ph_register_files`` left at its default (``'ncc'``) the run
registers every file, segments the cells on the registered AF750 plane and
measures. The same well written already aligned, and run with the
registration off, is the reference: the stored transforms equal the known
shifts, the cell masks equal the reference masks, and every cell's
intensity features equal the reference values. The shifted well run with
the registration off is the negative control: its cell masks and AF750
features differ from the reference.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from spacr.ops_store import read_table
from spacr.project_layout import well_dir
from tests.conftest import MISSING_CHANNEL_AXIS, check_cellpose_eval_call
from tests.test_ops_phenotype_run_v2 import SETTINGS, _placed, _ThresholdModel

SIZE = 160


class _BodyModel(_ThresholdModel):
    """Cells are the bright regions of the cell channel (the first channel of the cell stack, AF750 here)."""

    def eval(self, image, batch_size=8, resample=True, channels=None,
             channel_axis=MISSING_CHANNEL_AXIS, z_axis=None, normalize=True,
             rescale=None, diameter=None, flow_threshold=0.4,
             cellprob_threshold=0.0, do_3D=False, anisotropy=None,
             flow3D_smooth=0, stitch_threshold=0.0, min_size=15,
             max_size_fraction=0.4, niter=None, augment=False,
             tile_overlap=0.1, bsize=None, compute_masks=True, progress=None):
        """Label the cell channel above half its maximum, so a misregistered AF750 plane moves the cells."""
        from scipy import ndimage

        check_cellpose_eval_call(image, channel_axis, require_channel_axis=False)
        plane = np.asarray(image, float)
        plane = plane[..., 0] if plane.ndim == 3 else plane
        labels, _n = ndimage.label(plane > plane.max() / 2.0)
        return labels, None, None


@pytest.fixture
def models(monkeypatch):
    """Threshold models in place of Cellpose: nuclei on DAPI, cells on AF750."""
    def fake(settings, gpu, key="cellpose_model"):
        """A nucleus model or a cell model, by setting name."""
        return _ThresholdModel(grow=0) if "nucleus" in key else _BodyModel()

    monkeypatch.setattr(ops_engine, "_cellpose_model", fake)
WITHIN = (4, -3)
CROSS = (-6, 5)
CHANNELS = "DAPI,GFP,A594,AF750"
ACQUISITIONS = {"p1": "DAPI,GFP,A594", "p2": "AF750", "register_on": "A594"}


def _truth(site):
    """True planes on the target grid: DAPI discs inside wider stained cells, away from the border."""
    rng = np.random.default_rng(100 + site)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    planes = {name: rng.normal(10, 1, (SIZE, SIZE)) for name in ("DAPI", "GFP", "A594", "AF750")}
    centres = [(y, x) for y in range(36, SIZE - 30, 30) for x in range(36, SIZE - 30, 30)]
    for index, (cy, cx) in enumerate(centres):
        cy, cx = cy + int(rng.integers(-3, 4)), cx + int(rng.integers(-3, 4))
        distance = np.hypot(yy - cy, xx - cx)
        planes["DAPI"][distance < 4] += 200
        planes["AF750"][distance < 9] += 120
        planes["A594"][distance < 9] += 60 + 15 * (index % 5)
        planes["A594"][distance < 4] += 40
        planes["GFP"][distance < 9] += 20 + 10 * (index % 3)
    return {k: v.astype(np.uint16) for k, v in planes.items()}


def _moving(plane, shift):
    """The file content whose registration transform is ``shift`` (``_ph_shift_plane`` sign)."""
    return np.roll(plane, (-shift[0], -shift[1]), axis=(0, 1))


def _tiles(root, shifted):
    first, second = root / "p1", root / "p2"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    for site in (0, 1):
        truth = _truth(site)
        within = WITHIN if shifted else (0, 0)
        cross = CROSS if shifted else (0, 0)
        tifffile.imwrite(first / f"20X_B_A1_DAPI-GFP_Site-{site}.tif",
                         np.stack([truth["DAPI"], truth["GFP"]]))
        tifffile.imwrite(first / f"20X_B_A1_A594_Site-{site}.tif", _moving(truth["A594"], within))
        tifffile.imwrite(second / f"20X_B_A1_A594_Site-{site}.tif", _moving(truth["A594"], cross))
        tifffile.imwrite(second / f"20X_B_A1_AF750_Site-{site}.tif", _moving(truth["AF750"], cross))


def _run(root, shifted, extra):
    _tiles(root / "tiles", shifted)
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db)
    settings = {**SETTINGS, "dst_root": str(run), "phenotype_source": str(root / "tiles"),
                "ops_ph_channels": CHANNELS, "ops_ph_acquisitions": ACQUISITIONS,
                "ops_ph_secondary_channels": "AF750", "ops_ph_secondary_window": SIZE,
                **extra}
    if "ops_ph_register_files" not in extra:
        settings.pop("ops_ph_register_files", None)
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(run), "A1"))
    masks = {}
    folder = os.path.join(well_dir(str(run), "A1"), "phenotype_masks")
    for name in sorted(os.listdir(folder)):
        if name.endswith(".npz"):
            with np.load(os.path.join(folder, name)) as stored:
                masks[name] = {key: stored[key] for key in stored.files}
    return db, cells, masks


def test_the_default_registration_places_masks_and_features_at_the_known_shifts(tmp_path, models):
    db, cells, masks = _run(tmp_path / "shifted", True, {})
    _db, reference, reference_masks = _run(
        tmp_path / "aligned", False,
        {"ops_ph_register_files": "none", "ops_ph_secondary_registration": "none"})

    table = read_table(db, "ops_phenotype_registration")
    rows = table.set_index(["site", "token"])
    for site in (0, 1):
        expected = {"A594": WITHIN, "A594@1": CROSS, "AF750": CROSS}
        assert {t for s, t in rows.index if s == site} == set(expected)
        for token, shift in expected.items():
            row = rows.loc[(site, token)]
            assert (row["dy"], row["dx"]) == pytest.approx(shift, abs=0.05), (site, token)
            assert np.allclose([row["m11"], row["m12"], row["m21"], row["m22"]], [1, 0, 0, 1])
            assert int(row["fallback"]) == 0
        assert rows.loc[(site, "AF750"), "route"] == "rides:A594@1"

    _db, control, control_masks = _run(
        tmp_path / "unregistered", True,
        {"ops_ph_register_files": "none", "ops_ph_secondary_registration": "none"})
    assert any(not np.array_equal(control_masks[name]["cells"], reference_masks[name]["cells"])
               for name in reference_masks)

    assert sorted(masks) == sorted(reference_masks) and masks
    for name, arrays in masks.items():
        for key, value in arrays.items():
            if np.issubdtype(np.asarray(value).dtype, np.integer) and np.asarray(value).ndim == 2:
                np.testing.assert_array_equal(value, reference_masks[name][key], err_msg=(name, key))

    assert len(cells) == len(reference) and len(cells) >= 2 * 16
    keys = ["site", "label"]
    cells = cells.sort_values(keys).reset_index(drop=True)
    reference = reference.sort_values(keys).reset_index(drop=True)
    np.testing.assert_array_equal(cells[keys].to_numpy(), reference[keys].to_numpy())
    if "secondary_coverage" in cells.columns:
        assert (cells["secondary_coverage"] == 1.0).all()
    intensity = [c for c in reference.columns if c in cells.columns
                 and any(ch in c.lower() for ch in ("a594", "af750", "gfp", "dapi"))
                 and "intensity" in c.lower() and pd.api.types.is_numeric_dtype(reference[c])]
    assert any("af750" in c.lower() for c in intensity)
    assert any("a594" in c.lower() for c in intensity)
    for column in intensity:
        np.testing.assert_allclose(cells[column].to_numpy(float), reference[column].to_numpy(float),
                                   rtol=1e-6, atol=1e-6, equal_nan=True, err_msg=column)


def test_a_failed_registration_qc_is_in_ops_report_before_the_run_stops(tmp_path, models):
    """A well whose file registration fails its QC writes its rows and ``ph_secondary`` first.

    Field 1 of the second acquisition is noise, so its A594@1 pair is
    rejected, and with fewer than 6 accepted fields no model gives it a
    transform: the run stops at the well. Before it stops, the well's
    ``ops_report.json`` holds ``ph_secondary`` with ``status`` ``'fail'``,
    the reasons and the per-token QC, and the ``ops_phenotype_registration``
    rows of both fields are in the store.
    """
    import json

    root = tmp_path / "failing"
    _tiles(root / "tiles", True)
    noise = np.random.default_rng(7).integers(0, 4000, (SIZE, SIZE)).astype(np.uint16)
    tifffile.imwrite(root / "tiles" / "p2" / "20X_B_A1_A594_Site-1.tif", noise)
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db)
    settings = {**SETTINGS, "dst_root": str(run), "phenotype_source": str(root / "tiles"),
                "ops_ph_channels": CHANNELS, "ops_ph_acquisitions": ACQUISITIONS,
                "ops_ph_secondary_channels": "AF750", "ops_ph_secondary_window": SIZE}
    settings.pop("ops_ph_register_files", None)
    with pytest.raises(ops_engine.PhenotypeRegistrationError, match="failed its QC"):
        ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    with open(os.path.join(well_dir(str(run), "A1"), "ops_report.json"),
              encoding="utf-8") as handle:
        written = json.load(handle)["ph_secondary"]
    assert written["status"] == "fail"
    assert written["reasons"] and any("A594@1" in reason for reason in written["reasons"])
    assert written["tokens"]["A594@1"]["status"] == "fail"
    assert written["tokens"]["A594"]["status"] == "pass"
    table = read_table(db, "ops_phenotype_registration")
    assert sorted(set(table["site"].astype(int))) == [0, 1]
    rejected = table[(table["token"] == "A594@1") & (table["site"].astype(int) == 1)]
    assert int(rejected["fallback"].iloc[0]) == 1
