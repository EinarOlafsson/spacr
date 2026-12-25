"""Item 1214b: the G8 rule of OPS (``ops_ph_extra_nuclei``) is Measure's default.

A cell with several nuclei: ``extra_nuclei`` ``'drop_exclude'`` (the default
since schema 1184) gives the cell one nucleus row, its nucleus of largest
overlap, keeps every nucleus out of the cytoplasm and writes ``n_nuclei`` on
the cell row, as OPS does. ``'merge'`` measures the cell's nuclei as one.
``'drop'``, the value of settings stamped before schema 1184, keeps a row for
every nucleus and adds no column. Measure and OPS split a cell's nuclei with
one function, ``spacr.measure._cell_nuclei``.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_measure_crop_core_synth import _settings_for, _write_stack

#: Raw nucleus labels of :func:`_field`.
LARGE, SMALL, SINGLE = 1, 2, 3


def _disc(shape, centre, radius):
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    return (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius ** 2


def _field():
    """Cell 1 with two separate nuclei, cell 2 with one (as the OPS G8 test)."""
    shape = (70, 130)
    cells = np.zeros(shape, np.uint16)
    nuclei = np.zeros(shape, np.uint16)
    cells[5:60, 5:60] = 1
    nuclei[_disc(shape, (32, 20), 9)] = LARGE
    nuclei[_disc(shape, (32, 44), 7)] = SMALL
    cells[5:60, 65:120] = 2
    nuclei[_disc(shape, (32, 90), 10)] = SINGLE
    rng = np.random.default_rng(0)
    dna = np.where(nuclei > 0, 1000, 100).astype(np.uint16)
    other = rng.integers(400, 600, size=shape).astype(np.uint16)
    return np.stack([dna, other, cells, nuclei], axis=-1), cells, nuclei


def _measure(tmp_path, monkeypatch, **over):
    """Run Measure on the field; return ``{role: morphology frame}``."""
    from spacr import measure, utils

    data, _cells, _nuclei = _field()
    merged, name = _write_stack(tmp_path, data)
    settings = _settings_for(
        merged, channels=[0, 1], cell_mask_dim=2, nucleus_mask_dim=3,
        pathogen_mask_dim=None, cytoplasm=True, save_png=False, png_dims=[0, 1],
        **over)
    tables = {}

    def keep(morph_df, intensity_df, table_type, *args, **kwargs):
        """Record the frames instead of writing them."""
        tables[table_type] = (morph_df.copy(), intensity_df.copy())

    monkeypatch.setattr(utils, "_merge_and_save_to_database", keep)
    result = measure._measure_crop_core(0, [], name, settings)
    assert result[4] in ("", None), result[4]
    return tables


def _labels(frame):
    """The object labels of a measured frame (an intensity frame has two ``label`` columns)."""
    from spacr.measure import _frame_labels

    return [int(v) for v in _frame_labels(frame)]


def test_measure_default_is_drop_exclude():
    from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION, get_measure_crop_settings

    assert get_measure_crop_settings({})["extra_nuclei"] == "drop_exclude"
    row = max(v for v, change in DEFAULT_CHANGES.items() if "extra_nuclei" in change)
    assert DEFAULT_CHANGES[row] == {"extra_nuclei": "drop"}
    assert row <= SETTINGS_SCHEMA_VERSION


def test_drop_exclude_gives_one_nucleus_row_and_n_nuclei(tmp_path, monkeypatch):
    tables = _measure(tmp_path, monkeypatch)
    assert sorted(_labels(tables["nucleus"][0])) == [LARGE, SINGLE]
    assert sorted(_labels(tables["nucleus"][1])) == [LARGE, SINGLE]
    cell = tables["cell"][0].set_index("label")
    assert cell["n_nuclei"].dtype == np.int32
    assert cell.loc[1, "n_nuclei"] == 2 and cell.loc[2, "n_nuclei"] == 1


def test_no_nucleus_is_cytoplasm_under_any_mode(tmp_path, monkeypatch):
    _data, cells, nuclei = _field()
    want = int(((cells == 1) & (nuclei == 0)).sum())
    for mode in ("drop", "drop_exclude", "merge"):
        tables = _measure(tmp_path / mode, monkeypatch, extra_nuclei=mode)
        cytoplasm = tables["cytoplasm"][0].set_index("label")
        assert int(cytoplasm.loc[1, "cytoplasm_area"]) == want, mode


def test_merge_measures_the_union_as_one_nucleus(tmp_path, monkeypatch):
    _data, _cells, nuclei = _field()
    tables = _measure(tmp_path, monkeypatch, extra_nuclei="merge")
    nucleus = tables["nucleus"][0].set_index("label")
    assert sorted(nucleus.index.astype(int)) == [LARGE, SINGLE]
    assert int(nucleus.loc[LARGE, "nucleus_area"]) == int(np.isin(nuclei, [LARGE, SMALL]).sum())
    assert tables["cell"][0].set_index("label").loc[1, "n_nuclei"] == 2


def test_old_settings_keep_every_nucleus_row(tmp_path, monkeypatch):
    tables = _measure(tmp_path, monkeypatch, extra_nuclei="drop")
    assert sorted(_labels(tables["nucleus"][0])) == [LARGE, SMALL, SINGLE]
    assert "n_nuclei" not in tables["cell"][0].columns


def test_measure_and_ops_split_nuclei_with_one_function(tmp_path, monkeypatch):
    from spacr import measure, ops_sample

    calls = []
    split = measure._cell_nuclei

    def counted(*args, **kwargs):
        calls.append(1)
        return split(*args, **kwargs)

    monkeypatch.setattr(measure, "_cell_nuclei", counted)
    _measure(tmp_path, monkeypatch)
    assert len(calls) == 1
    _data, cells, nuclei = _field()
    pairing = measure._nucleus_pairing_options(
        {"ops_ph_extra_nuclei": "drop_exclude"}, prefix="ops_ph_")
    ops_sample._pair_nuclei_with_cells(nuclei.astype(np.int32), cells.astype(np.int32),
                                       pairing)
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["drop_exclude", "merge"])
def test_the_split_names_the_ops_nucleus(mode):
    """The kept nucleus is the one OPS keeps: largest overlap with the cell."""
    from spacr.measure import _apply_extra_nuclei

    _data, cells, nuclei = _field()
    out, further, counts = _apply_extra_nuclei(nuclei.copy(), cells.copy(), mode)
    assert counts == {1: 2, 2: 1}
    if mode == "drop_exclude":
        assert further == {SMALL}
        np.testing.assert_array_equal(out, nuclei)
    else:
        assert further == set()
        assert set(np.unique(out[cells == 1])) == {0, LARGE}
