"""Which fields are lost when one object lies over several cells (train 1643)."""
import re
import numpy as np
import pytest


def _field(kind, cells, pieces):
    d = np.zeros((140, 200, 6), np.uint16)
    d[..., :2] = np.random.default_rng(1).integers(1, 5000, (140, 200, 2))
    for c in range(3):
        d[10:70, 10 + 55 * c:65 + 55 * c, 2] = c + 1
        d[14:24, 25 + 55 * c:35 + 55 * c, 3] = c + 1
        d[60:66, 20 + 55 * c:26 + 55 * c, 4] = c + 1
        d[52:56, 20 + 55 * c:24 + 55 * c, 5] = c + 1
    plane = {"nucleus": 3, "pathogen": 4, "organelle": 5}[kind]
    if pieces:
        for c in range(cells):
            d[34:44, 30 + 55 * c:40 + 5 * c + 55 * c, plane] = 9
    else:
        d[34:44, 40:75 if cells == 2 else 150, plane] = 9
    return d


@pytest.mark.parametrize("merge", [True, False])
@pytest.mark.parametrize("extra", ["drop_exclude", "drop", "merge", "keep_all"])
def test_no_field_is_lost_to_an_object_over_several_cells(tmp_path, capfd, extra, merge):
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings

    merged = tmp_path / "merged"
    merged.mkdir()
    names, n = {}, 0
    for kind in ("nucleus", "pathogen", "organelle"):
        for cells in (2, 3):
            for pieces in (False, True):
                n += 1
                names[f"plate1_A01_{n}"] = (kind, cells, "pieces" if pieces else "connected")
                np.save(merged / f"plate1_A01_{n}.npy", _field(kind, cells, pieces))
    s = get_measure_crop_settings({})
    s.update(src=str(tmp_path), channels=[0, 1], cell_mask_dim=2, nucleus_mask_dim=3,
             pathogen_mask_dim=4, organelle_mask_dim=5, cell_min_size=0, nucleus_min_size=0,
             pathogen_min_size=0, cytoplasm_min_size=0, organelle_min_size=0, save_png=False,
             save_arrays=False, plot=False, verbose=False, n_jobs=1, uninfected=True,
             homogeneity=False, radial_dist=False, calculate_correlation=False, zernike=False,
             distance_gaussian_sigma=0, merge_edge_pathogen_cells=merge, extra_nuclei=extra)
    measure_crop(s)
    out = "".join(capfd.readouterr())
    lost = sorted(set(re.findall(r"\[measure\] (plate1_A01_\d+)\.npy failed", out)),
                  key=lambda v: int(v.split("_")[-1]))
    kinds = sorted(set(re.findall(r"(\w+Error)\b", out)))
    assert not lost, (f"extra={extra} merge={merge} " + str([names[v] for v in lost]) + str(kinds))
    assert "Successfully completed run" in out


#: Shapes of BBBC021 nuclei that spaCR 1.5.1.7 lost or kept (item 1243): the
#: columns the nucleus covers per cell strip (0 is background), its rows, the
#: specks of the same label as (strip, pixels), and the cells it does not touch.
SPECKS = {
    "speck_in_a_cell_the_nucleus_touches": ([(7, 2), (10, 38)], 20, [(7, 2)], ()),
    "specks_in_a_cell_it_misses": ([(186, 29)], 28, [(186, 1), (189, 1), (189, 1)], (189,)),
    "speck_outside_every_cell": ([(95, 36), (0, 1)], 20, [(0, 1)], ()),
    "speck_and_a_nucleus_over_four_cells": (
        [(120, 2), (122, 24), (123, 4), (126, 1)], 25, [(123, 1)], ()),
}


def _speck_field(strips, rows, specks, far):
    d = np.zeros((120, 200, 4), np.uint16)
    d[..., :2] = np.random.default_rng(2).integers(1, 5000, (120, 200, 2))
    where, col = {}, 40
    for i, (cell, width) in enumerate(strips):
        lo = col - (20 if i == 0 else 0)
        hi = col + width + (20 if i == len(strips) - 1 else 0)
        d[5:100, lo:hi, 2] = cell
        d[20:20 + rows, col:col + width, 3] = 50
        where[cell], col = col, col + width
    for n, cell in enumerate(far):
        where[cell] = col + 30 + 25 * n
        d[5:100, where[cell] - 5:where[cell] + 15, 2] = cell
    for n, (cell, size) in enumerate(specks):
        d[75 + 6 * n:75 + 6 * n + size, where[cell], 3] = 50
    return d


def _measure_planes(root, fields, **over):
    """``{field: ([(cell_id, area) per nucleus], cell labels)}`` of a Measure run."""
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings
    from spacr.tabular import read_table

    (root / "merged").mkdir()
    for stem, data in fields.items():
        np.save(root / "merged" / f"{stem}.npy", data)
    last = next(iter(fields.values())).shape[-1]
    s = get_measure_crop_settings({})
    s.update(src=str(root), channels=[0], cell_mask_dim=last - 2, nucleus_mask_dim=last - 1,
             pathogen_mask_dim=None, cell_min_size=177, nucleus_min_size=177,
             cytoplasm_min_size=0, save_png=False, save_arrays=False, plot=False,
             verbose=False, n_jobs=1, homogeneity=False, radial_dist=False,
             calculate_correlation=False, zernike=False, distance_gaussian_sigma=0,
             merge_edge_pathogen_cells=True)
    s.update(over)
    measure_crop(s)
    db = str(root / "measurements" / "measurements.db")
    nuclei = read_table(db, table="nucleus", report=None)
    cells = read_table(db, table="cell", report=None)
    return {stem: (
        [(0 if np.isnan(r.cell_id) else int(r.cell_id), int(r.nucleus_area))
         for r in nuclei[nuclei["file_name"] == stem].itertuples()],
        sorted(int(v) for v in cells[cells["file_name"] == stem]["object_label"]))
        for stem in fields}


def test_specks_of_a_nucleus_label_do_not_lose_the_field(tmp_path):
    """Every connected piece was given a cell on its own, so one label could end on two.

    The nucleus keeps its pixels in the cell it overlaps most and outside
    every cell; those in another cell, specks included, are removed.
    """
    fields = {f"plate1_A01_{n}": _speck_field(*shape)
              for n, shape in enumerate(SPECKS.values(), 1)}
    want = {}
    for stem, data in fields.items():
        cell, nucleus = data[..., 2], data[..., 3]
        inside = cell[nucleus > 0]
        best = int(np.bincount(inside[inside > 0]).argmax())
        area = int(((nucleus > 0) & np.isin(cell, (0, best))).sum())
        want[stem] = ([(best, area)], [int(v) for v in np.unique(cell) if v])
    got = _measure_planes(tmp_path, fields)
    named = dict(zip(fields, SPECKS))
    assert {named[k]: v for k, v in got.items()} == {named[k]: v for k, v in want.items()}


#: Settings as 1.5.1.7 saved them: no stamp and no spanning_merge.
OLD_CSV = ("Key,Value\nchannels,\"[0, 1]\"\ncell_mask_dim,2\nnucleus_mask_dim,3\n"
           "merge_edge_pathogen_cells,True\n")


def _cli(path, *overrides):
    from spacr import cli

    return cli.resolve_settings(cli.MODULES["measure"], str(path), overrides)


def _gui(path):
    from types import SimpleNamespace

    from spacr.qt.screens.app_screen import AppScreen
    from spacr.settings import get_measure_crop_settings

    form = SimpleNamespace(collect=lambda: get_measure_crop_settings({}))
    return AppScreen._in_its_own_era(
        SimpleNamespace(_settings_model=form), AppScreen._load_settings_csv(str(path)))


def _python(path):
    from spacr.cli import load_settings_file
    from spacr.settings import get_measure_crop_settings

    return get_measure_crop_settings(load_settings_file(str(path)))


@pytest.mark.parametrize("read", [_cli, _gui, _python])
def test_a_file_without_a_stamp_keeps_cells_apart_unless_it_says_merge(tmp_path, caplog, read):
    path = tmp_path / "settings.csv"
    path.write_text(OLD_CSV)
    assert read(path)["spanning_merge"] == "best_parent"
    said = [r for r in caplog.messages if "are kept apart" in r]
    assert len(said) == (0 if read is _python else 1)
    path.write_text(OLD_CSV + "spanning_merge,merge\n")
    assert read(path)["spanning_merge"] == "merge"


@pytest.mark.parametrize("read", [_cli, _gui])
def test_a_stamp_before_976_is_refused_or_joins_as_it_ran(tmp_path, read):
    path = tmp_path / "settings.csv"
    path.write_text(OLD_CSV + "spacr_settings_version,975\n")
    with pytest.raises(Exception, match="spanning_merge"):
        read(path)
    path.write_text(OLD_CSV + "spacr_settings_version,975\nops_replay_old_settings,True\n")
    assert read(path)["spanning_merge"] == "merge"


def test_an_ops_file_without_a_stamp_keeps_cells_apart():
    from spacr.settings import _fold_older_defaults

    settings = {}
    _fold_older_defaults(settings, 0, known={"ops_ph_spanning_merge"})
    assert settings["ops_ph_spanning_merge"] == "best_parent"


@pytest.mark.parametrize("case, joined", [
    ("stamp before 976", 1), ("no stamp", None), ("new file", None),
    ("merge without a shared nucleus", 0)])
def test_a_run_says_whether_it_joins_cells_and_how_many(tmp_path, capfd, case, joined):
    """One nucleus over two cells, measured with the value each settings file gives."""
    from spacr.settings import SETTINGS_SCHEMA_VERSION

    stamp = {"stamp before 976": "spacr_settings_version,975\nops_replay_old_settings,True\n",
             "new file": f"spacr_settings_version,{SETTINGS_SCHEMA_VERSION}\n",
             "merge without a shared nucleus": "spanning_merge,merge\n"}.get(case, "")
    path = tmp_path / "settings.csv"
    path.write_text(OLD_CSV + stamp)
    mode = _cli(path)["spanning_merge"]
    strips = [(1, 30)] if joined == 0 else [(1, 20), (2, 14)]
    got = _measure_planes(tmp_path, {"plate1_A01_1": _speck_field(strips, 20, [], (2,) * (joined == 0))},
                          spanning_merge=mode)
    out = "".join(capfd.readouterr())
    assert mode == ("best_parent" if joined is None else "merge")
    assert ("Cells that share a nucleus are joined (rule of versions up to 1.5.1.7). "
            "Set spanning_merge to best_parent to keep them apart." in out) is (joined is not None)
    line = "Cells joined into a neighbour by a shared nucleus: "
    assert (line in out) is (joined is not None)
    if joined is not None:
        assert f"{line}{joined} in 1 field(s)." in out
    assert got["plate1_A01_1"][1] == ([1] if joined else [1, 2])
