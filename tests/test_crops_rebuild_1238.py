"""``spacr crops --rebuild`` on a finished plate whose crop store is still there."""
from __future__ import annotations

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module
from spacr.crop_store import class_dir
from tests.test_crops_resume_rebuild_p0 import (_build, _crop_root, _pixels, _rows,
                                                _same, fixture, models)  # noqa: F401


@pytest.fixture(params=[False, True], ids=["streamed", "saved"])
def built(request, tmp_path, models):
    root = tmp_path / "p"
    settings = _build(root, request.param, True)
    crop_root = _crop_root(root, settings)
    return root, settings, crop_root, _rows(root), _pixels(crop_root, _rows(root))


def test_rebuild_over_an_intact_store_keeps_the_rows_and_pixels(built):
    root, settings, crop_root, rows, pixels = built
    report = crops_module.cut_project_crops(root / "run", rebuild=True)
    assert not report["wells"]["A1"].get("resumed")
    again = _rows(root)
    assert len(again) == len(rows) == 8
    _same(_pixels(crop_root, again), pixels)


def test_rebuild_drops_crops_of_cells_no_longer_chosen(built):
    root, settings, crop_root, rows, pixels = built
    report = crops_module.cut_project_crops(
        root / "run", rebuild=True, wells=["A1"], fields=[0])
    assert len(_rows(root)) < 8
    assert class_dir(crop_root, fixture.PLATE, "A1", "cell").exists()


def test_rebuild_names_the_chosen_cells_whose_field_has_no_mask(built, monkeypatch, capsys):
    from spacr import ops_engine as oe

    root, settings, crop_root, rows, pixels = built
    real = oe._ph_mask_paths

    def without_site_one(*args, **kwargs):
        """The mask paths with the second field's mask missing."""
        paths = dict(real(*args, **kwargs))
        paths.pop(1, None)
        return paths

    monkeypatch.setattr(oe, "_ph_mask_paths", without_site_one)
    report = crops_module.cut_project_crops(root / "run", rebuild=True)
    entry = report["wells"]["A1"]
    assert entry["uncut_fields"] == [1]
    assert entry["uncut_cells"] > 0
    assert entry["crops"] + entry["uncut_cells"] == len(rows)
    assert crops_module.crops_main([str(root / "run"), "--rebuild"]) == 1
    assert "got no crop" in capsys.readouterr().err
    monkeypatch.undo()
    clean = crops_module.cut_project_crops(root / "run", rebuild=True)
    assert "uncut_cells" not in clean["wells"]["A1"]
    assert crops_module.crops_main([str(root / "run"), "--rebuild"]) == 0


def test_a_rebuild_that_cuts_no_well_ends_with_an_error(built, monkeypatch, capsys):
    """A rebuild with channel names the project does not hold skipped every well and returned 0."""
    root, settings, crop_root, rows, pixels = built
    monkeypatch.setattr(crops_module, "cut_project_crops", lambda *a, **k: {
        "wells": {"A1": {"skipped": "no cell table or no tiles"}}})
    assert crops_module.crops_main([str(root / "run"), "--rebuild"]) == 2
    assert "not cut again" in capsys.readouterr().err
    assert crops_module.crops_main([str(root / "run")]) == 0
