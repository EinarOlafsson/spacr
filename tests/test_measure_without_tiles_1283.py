"""Item 1283: a finished well is measured, owned, linked and cropped again after its tiles were deleted.

A well of two phenotype acquisitions (the second one moved by a fraction of a
pixel), with flat-field correction and a cell for the seam rescue, is run from
tiles to report. Then the tiles are gone and so are the measurements, and the
phases from ``ph_measure`` on run again, each on its own. The images, masks,
shifts, flat-field maps and placements are those of the project, so every table
and crop is the same.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
ndimage = pytest.importorskip("scipy.ndimage")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine, ops_flatfield                                          # noqa: E402
from spacr.crop_store import class_dir                                               # noqa: E402
from spacr.settings import SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY             # noqa: E402
from tests import test_every_finished_well_step_without_tiles_1283 as steps          # noqa: E402
from tests import test_ops_new_genotypes_from_tiles_1276 as plate                    # noqa: E402

SPACR_TEST_LAYOUT = "v1"  # the finished projects have the v1 folders

CHANNELS = ("DAPI", "GFP", "A594", "AF750")
SECOND = (-2.4, 1.3)
SETTINGS = {"ops_flatfield": "exact", "ops_flatfield_build": "auto", "ops_ph_segment_flatfield": True,
            "ops_ph_acquisitions": {"phenotype": "DAPI,GFP,A594", "phenotype_af750": "AF750",
                                    "register_on": "A594"}}


def _two_acquisitions(real):
    """The tile writer of the plate, its files in two folders; A594 is imaged again in the second."""
    def write(raw, folder):
        """Write the tiles, move AF750 to the second folder and shift it by a fraction of a pixel."""
        steps._shifted(real)(raw, folder)
        first, second = folder / "phenotype", folder / "phenotype_af750"
        first.mkdir()
        second.mkdir()
        for path in sorted(folder.glob("*.tif")):
            if "_A594_" in path.name or "_AF750_" in path.name:
                moved = ndimage.shift(tifffile.imread(path).astype(float), SECOND, order=1,
                                      mode="nearest")
                tifffile.imwrite(second / path.name, np.rint(moved).astype(np.uint16))
            if "_AF750_" in path.name:
                path.unlink()
            else:
                shutil.move(path, first / path.name)
    return write


def _maps(folder):
    """Complete flat-field maps of the plate: a weak vignette per channel."""
    yy, xx = np.mgrid[:12, :12] / 5.5 - 1
    maps = {c: (1.0 - (0.02 + 0.01 * i) * (yy ** 2 + xx ** 2)).astype(np.float32)
            for i, c in enumerate(CHANNELS)}
    ops_flatfield.write_flat_maps(str(folder), plate.PLATE, maps, {
        c: {"how": "test", "offset": 90.0, "centre": 1.0, "flat_min": float(m.min()),
            "flat_max": float(m.max())} for c, m in maps.items()}, [("A1", 0)])


@pytest.fixture(scope="module", params=["ome-zarr", "npz"])
def finished(request, tmp_path_factory):
    """The finished plate, with its masks beside the images or, as older runs, in the well folders."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    patch.setattr(plate, "WELLS", ("A1",))
    root = tmp_path_factory.mktemp("no_tiles_1283")
    more, run_ops = {**SETTINGS, "ops_ph_image_format": request.param}, ops_engine.run_ops
    _maps(root / "finished" / "flatfield")
    with patch.context() as first:
        first.setattr(plate, "_write_phenotype", _two_acquisitions(plate._write_phenotype))
        first.setattr(ops_engine, "run_ops", lambda settings, **rest: run_ops(
            {**settings, **more}, **rest))
        settings = {**plate._project(root, patch, "v1"), **more}
    run = root / "finished"
    moves = plate._rows(run, "ops_phenotype_registration", "A1")
    second = moves[moves["token"].eq("AF750")]
    assert len(second) == 5 and (np.abs(second["dy"] % 1 - 0.5) < 0.45).all()
    owners = pd.read_parquet(ops_engine._ph_cross_field_path(str(run), "A1"))
    assert (owners["owner_status"].eq("rescued") & owners["is_owner"]).sum() == 1
    masks = ops_engine._ph_mask_paths(str(run), plate.PLATE, "A1", settings)
    assert all(path.endswith(".npz") == (request.param == "npz") for path in masks.values())
    wanted = steps._state(run)
    shutil.move(root / "ph", root / "deleted")
    return root, settings, wanted


def _without_measurements(finished, target):
    """A copy of the plate without its measurements, ownership, links and crops."""
    shutil.copytree(finished[0] / "finished", target)
    for well in plate.WELLS:
        shutil.move(target / well / "phenotype_cells", target.parent / f"{target.name} parts {well}")
        os.remove(ops_engine._ph_cells_path(str(target), well))
        os.remove(ops_engine._ph_rescued_path(str(target), well))
        os.remove(ops_engine._ph_cross_field_path(str(target), well))
        shutil.rmtree(class_dir(target, plate.PLATE, well, "cell"))
    return {**finished[1], "dst_root": str(target)}


@pytest.mark.parametrize("left", ["nothing", "empty folders"])
def test_a_well_without_tiles_is_measured_again_with_the_same_result(finished, tmp_path, left):
    root, _settings, wanted = finished
    run = tmp_path / "run"
    settings = _without_measurements(finished, run)
    if left == "empty folders":
        for name in ("phenotype", "phenotype_af750"):
            (root / "ph" / name).mkdir(parents=True)
    try:
        for phases in (("ph_measure",), ("ph_ownership",), ("merge",), ("aggregate", "ph_tables"),
                       ("ph_crops",), ("report",)):
            out = ops_engine.run_ops(settings, phases=phases)
            if phases == ("ph_measure",):
                assert [out["wells"][w]["ph_fields"]["ph_measure"]["measured"]
                        for w in plate.WELLS] == [5]
    finally:
        shutil.rmtree(root / "ph", ignore_errors=True)
    steps._same(wanted, steps._state(run), left)


def test_a_partly_segmented_well_is_not_measured_without_its_tiles(finished, tmp_path, monkeypatch, capsys):
    """A placed field without masks stops ph_measure; one recorded as missing does not."""
    run = tmp_path / "run"
    settings = _without_measurements(finished, run)
    real = ops_engine._ph_mask_paths
    monkeypatch.setattr(ops_engine, "_ph_mask_paths", lambda *args, **rest: {
        site: path for site, path in real(*args, **rest).items() if site != 4})
    with pytest.raises(ValueError, match="must be the folder of phenotype tiles"):
        ops_engine.run_ops(settings, wells=["A1"], phases=("ph_measure",))
    assert "1 of 5 phenotype fields have no masks" in capsys.readouterr().out
    ops_engine._ph_record_missing(plate.PLATE, "A1", str(run), {4: "unreadable"})
    out = ops_engine.run_ops(settings, wells=["A1"], phases=("ph_measure",))
    assert out["wells"]["A1"]["ph_fields"]["ph_measure"]["measured"] == 4


def test_incomplete_flat_field_maps_still_need_the_tiles(finished, tmp_path):
    """The run would have to build the maps from the tiles, so it does not go on without them."""
    run = tmp_path / "run"
    settings = _without_measurements(finished, run)
    shutil.rmtree(run / "flatfield")
    with pytest.raises(ValueError, match="must be the folder of phenotype tiles"):
        ops_engine.run_ops(settings, phases=("ph_measure",))


@pytest.fixture
def other_wells(finished):
    """The tile folder holds files of well B7 only."""
    folder = finished[0] / "ph"
    for path in sorted((finished[0] / "deleted").rglob("*_A2_*.tif")):
        place = folder / path.parent.name / path.name.replace("_A2_", "_B7_")
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, place)
    yield folder
    shutil.rmtree(folder)


@pytest.mark.parametrize("phases", ["ph_measure", "ph_crops"])
@pytest.mark.parametrize("stored", [True, False], ids=["images stored", "images missing"])
def test_the_command_line_fails_for_a_well_whose_images_are_nowhere(
        finished, other_wells, tmp_path, monkeypatch, capsys, caplog, phases, stored):
    """The folder names other wells: the project serves the well, or the run ends with an error naming it."""
    from spacr import cli, crops

    run = tmp_path / "run"
    settings = _without_measurements(finished, run) if phases == "ph_measure" else {
        **finished[1], "dst_root": str(run), "crop_margin_px": 2}
    if phases == "ph_crops":
        shutil.copytree(finished[0] / "finished", run)
    if not stored:
        monkeypatch.setattr(crops, "_project_stored_fields", lambda *_a: {})
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        **settings, "ops_phases": phases, SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION}))
    code = cli.main(["ops", "--settings", str(path), "--no-preflight"])
    said = "".join(capsys.readouterr()) + caplog.text
    assert code == (cli.EXIT_OK if stored else cli.EXIT_RUNTIME), said[-3000:]
    assert ("no phenotype images of well(s) A1." in said) is not stored
