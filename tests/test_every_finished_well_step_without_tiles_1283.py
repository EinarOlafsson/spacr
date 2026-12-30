"""Item 1283: no step on a finished well takes anything from the phenotype tile folder.

A two-well plate is run from tile files to report. Its cytoplasm channels are
shifted against DAPI, so a channel read without its recorded shift gives other
values, and one cell of the overlap was not segmented in its nearest field, so
the seam rescue has a cell to move. Then the tile folder is complete, missing,
empty, full of links to deleted files, or lacks some files of each field, and
every step that runs on a finished well is run on a copy: the crops, the
merged field rows, the ownership with the seam rescue, the merge and the plate
tables, ``reown-fields``, the feature recompute and ``repair-inf``.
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
pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine, store, store_inf_repair                        # noqa: E402
from spacr.crop_store import _index_rows, read_crops                         # noqa: E402
from tests import test_ops_new_genotypes_from_tiles_1276 as plate            # noqa: E402

SPACR_TEST_LAYOUT = "v1"  # the finished projects have the v1 folders

STATES = ("complete", "missing", "empty", "links", "partial")
SHIFT = (3, -2)
#: A cell of fields 0, 2 and 3 (row, column in field 3, its nearest field), not segmented there.
UNSEEN = (3, 283, 74)
PLANTED = "cell_a594_mean_intensity"


def _shifted(real):
    """The tile writer of the plate, with moved cytoplasm channels and a cell too dim in field 3."""
    def write(raw, folder):
        """Write the tiles, then change them."""
        real(raw, folder)
        yy, xx = np.mgrid[:plate.TILE, :plate.TILE]
        for path in sorted(folder.glob("*_A1_*.tif")):
            data = tifffile.imread(path)
            if path.stem.endswith(f"Site-{UNSEEN[0]}"):
                near = np.hypot(yy - UNSEEN[1], xx - UNSEEN[2]) < 22
                data[..., near] = np.minimum(data[..., near], 5000)
            if "_DAPI-GFP_" not in path.name:
                data = np.roll(data, SHIFT, (0, 1))
            tifffile.imwrite(path, data)
    return write


@pytest.fixture(scope="module")
def finished(tmp_path_factory, request):
    """The finished plate, made once: ``(folder, settings)``; tests work on copies."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    root = tmp_path_factory.mktemp("tiles_1283")
    patch.setattr(plate, "_write_phenotype", _shifted(plate._write_phenotype))
    settings = plate._project(root, patch, "v1")
    moves = plate._rows(root / "finished", "ops_phenotype_registration", "A1")
    assert set(zip(moves["dy"].round(), moves["dx"].round())) == {(-SHIFT[0], -SHIFT[1])}
    for well in plate.WELLS:
        owners = pd.read_parquet(ops_engine._ph_cross_field_path(str(root / "finished"), well))
        assert owners.loc[owners["owner_status"].eq("rescued") & owners["is_owner"],
                          "site"].tolist() == [UNSEEN[0]]
    return root, settings


@pytest.fixture
def tiles(finished, tmp_path):
    """``put(state)``: bring the tile folder of the plate into a state; the whole folder afterwards."""
    folder, away = finished[0] / "ph", finished[0] / "ph_away"
    os.rename(folder, away)

    def put(state):
        """Make the folder again in one of :data:`STATES`."""
        shutil.rmtree(folder, ignore_errors=True)
        if state == "missing":
            return
        folder.mkdir()
        for path in sorted(away.glob("*.tif")) if state != "empty" else ():
            site = int(path.stem.rsplit("-", 1)[1])
            gone = ("_A594_", "_DAPI-GFP_", "_AF750_")[site % 3]
            if state == "links":
                (folder / path.name).symlink_to(tmp_path / "deleted" / path.name)
            elif state == "complete" or gone not in path.name:
                shutil.copy2(path, folder / path.name)

    yield put
    shutil.rmtree(folder, ignore_errors=True)
    os.rename(away, folder)


def _state(run):
    """Every table of the store and of the run folder, and the pixels of every crop."""
    found = {}
    with store.open(str(run / "measurements")) as opened:
        for name in opened.tables():
            found[name] = opened.sql(f'SELECT * FROM "{name}"')
    for path in sorted(run.rglob("*.parquet")):
        name = path.relative_to(run)
        if not name.parts[0].startswith("measurements") and not any(
                p.startswith(".") for p in name.parts):
            found[str(name)] = pd.read_parquet(path)
    for well in plate.WELLS:
        rows = _index_rows(run / "measurements", plate.PLATE, well, "cell")
        found[f"crops {well}"] = [image for image, _mask in read_crops(str(run), rows)]
        assert found[f"crops {well}"]
    return found


def _same(one, two, state):
    """Both hold the same tables and crops, value for value."""
    assert set(one) == set(two), state
    for name, first in one.items():
        if isinstance(first, list):
            assert len(first) == len(two[name]), (state, name)
            for a, b in zip(first, two[name]):
                np.testing.assert_array_equal(a, b, err_msg=f"{state}: {name}")
        else:
            pd.testing.assert_frame_equal(first, two[name], obj=f"{state}: {name}")


def _plant_inf(run):
    """One value of a shifted channel lost to inf in the stored cell table of A1."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.test_store_repair_inf_1201 import _catalog, _head, _rewrite

    project = str(run / "measurements")
    rel = next(r for r, (table, _p, well) in store._part_index(project).items()
               if table == "cell" and well == "A1")
    data = pq.read_table(os.path.join(project, rel))
    values = data.column(PLANTED).to_numpy().copy()
    values[0] = np.inf
    _rewrite(project, rel, data.set_column(data.schema.get_field_index(PLANTED), PLANTED, pa.array(
        values, data.schema.field(PLANTED).type)))
    _catalog(project, "UPDATE spacr_runs SET code_sha = ?", [_head()])
    return project


def _crops(run, settings, _work):
    """New crops, with settings under which the registration would run again."""
    out = ops_engine.run_ops({**settings, "crop_margin_px": 2,
                              "ops_ph_register_min_ncc_bandpass": 0.12}, phases=("ph_crops",))
    for well in out["ph_crops"]["wells"].values():
        assert well["crops"] and not well.get("resumed") and "uncut_cells" not in well


def _merged_rows(_run, settings, _work):
    """The image row of every field."""
    out = ops_engine.run_ops(settings, phases=("ph_merged",))
    assert [out["wells"][w]["ph_merged"]["written"] for w in plate.WELLS] == [5, 5]


def _rebuild(_run, settings, _work):
    """Ownership with the seam rescue, links, plate tables, crops and report, as a plate run ends."""
    ops_engine.run_ops(settings, phases=("ph_masks", "ph_ownership", "merge", "aggregate",
                                         "ph_tables", "ph_crops", "report"))


def _reown(run, settings, _work):
    """``spacr store reown-fields``."""
    assert ops_engine.reown_cross_field(
        str(run), settings=settings)["wells"][0]["rescued"] == 1


def _recompute(run, _settings, _work):
    """``spacr store recompute-features``."""
    assert store_inf_repair.recompute_families(
        run, ["changed", "neighbours"], workers=1, removed_columns="keep",
        say=lambda _t: None)["state"] == "complete"


def _repair(run, _settings, work):
    """``spacr store repair-inf``."""
    done = store_inf_repair.repair_inf(_plant_inf(run), work=str(work))
    assert done["patched"] and not done["still_inf"] and not done["unreproduced"]


STEPS = {"crops": _crops, "merged rows": _merged_rows, "rebuild": _rebuild, "reown": _reown,
         "recompute": _recompute, "repair-inf": _repair}


@pytest.mark.parametrize("step", STEPS)
def test_a_step_on_a_finished_well_gives_one_result_in_every_state_of_the_tile_folder(
        finished, tiles, tmp_path, step):
    wanted = None
    for state in STATES:
        run = tmp_path / state
        shutil.copytree(finished[0] / "finished", run)
        tiles(state)
        STEPS[step](run, {**finished[1], "dst_root": str(run)}, tmp_path / f"work {state}")
        found = _state(run)
        wanted = wanted or found
        _same(wanted, found, state)
        shutil.rmtree(run)


def test_a_well_with_a_field_that_is_not_stored_still_reads_the_folder(
        finished, tiles, tmp_path, monkeypatch):
    """A1 is cut from the project and A2, one field short, from its tiles; without tiles A2 is refused."""
    from spacr import crops

    real, listed, runs = crops._project_stored_fields, [], {}
    register = ops_engine._ph_registered_or_reported

    def stored(project, name, well, channels):
        """The stored fields, one of A2 left out."""
        found = real(project, name, well, channels)
        return {s: n for s, n in found.items() if well != "A2" or s != 0}

    def registered(db, name, well, *rest):
        """Which wells are matched to files."""
        listed.append(well)
        return register(db, name, well, *rest)

    tiles("complete")
    for short in (False, True):
        runs[short] = tmp_path / f"run {short}"
        shutil.copytree(finished[0] / "finished", runs[short])
        with monkeypatch.context() as patch:
            patch.setattr(ops_engine, "_ph_registered_or_reported", registered)
            if short:
                patch.setattr(crops, "_project_stored_fields", stored)
            _crops_only(runs[short], finished[1])
    assert listed == ["A2"]
    _same(_state(runs[False]), _state(runs[True]), "one field not stored")
    tiles("missing")
    monkeypatch.setattr(crops, "_project_stored_fields", stored)
    with pytest.raises(ValueError, match="must be the folder of phenotype tiles"):
        _crops_only(runs[True], finished[1])


def _crops_only(run, settings):
    """New crops under the settings of the run."""
    ops_engine.run_ops({**settings, "dst_root": str(run), "crop_margin_px": 2}, phases=("ph_crops",))


def test_the_record_of_ph_tables_holds_every_well(finished, tmp_path):
    """Items 1231 and 1282: two wells in one run, then each well on its own; the real phase writes the record."""
    run = tmp_path / "run"
    shutil.copytree(finished[0] / "finished", run)
    path = run / f"ops_ph_tables_{plate.PLATE}.json"

    def rows():
        """The cells written per well, from the record."""
        return {w: entry["rows"] for w, entry in json.loads(path.read_text())["wells"].items()}

    first = rows()
    assert list(first) == list(plate.WELLS) and all(first.values())
    for well in plate.WELLS:
        ops_engine.run_ops({**finished[1], "dst_root": str(run)}, wells=[well], phases=("ph_tables",))
        assert rows() == first


def test_a_named_well_without_images_is_an_error_and_a_plate_run_leaves_it_out(
        finished, tiles, tmp_path, monkeypatch):
    """The folder holds files of A1 only, and the project does not hold the images of A2."""
    from spacr import crops

    run, real = tmp_path / "run", crops._project_stored_fields
    shutil.copytree(finished[0] / "finished", run)
    for well in plate.WELLS:
        shutil.move(run / well / "phenotype_cells", tmp_path / well)
    tiles("complete")
    for path in sorted((finished[0] / "ph").glob("*_A2_*.tif")):
        path.unlink()
    settings = {**finished[1], "dst_root": str(run)}
    with monkeypatch.context() as patch:
        patch.setattr(crops, "_project_stored_fields", lambda project, name, well, channels: (
            {} if well == "A2" else real(project, name, well, channels)))
        with pytest.raises(ValueError, match=r"no phenotype images of well\(s\) A2\."):
            ops_engine.run_ops(settings, wells=["A1", "A2"], phases=("ph_measure",))
        assert not (run / "A1" / "phenotype_cells").exists(), "nothing is measured before the check"
        wells = ops_engine.run_ops(settings, phases=("ph_measure",))["wells"]
        assert wells["A1"]["ph_fields"]["ph_measure"]["measured"] == 5
        assert "no phenotype tiles for well A2" in wells["A2"]["ph_fields"]["skipped"]
    wells = ops_engine.run_ops(settings, wells=["A2"], phases=("ph_measure",))["wells"]
    assert wells["A2"]["ph_fields"]["ph_measure"]["measured"] == 5
