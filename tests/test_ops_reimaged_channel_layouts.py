"""Item 1212c follow-up: a run measures every channel of the Funk plate layouts from the right acquisition.

The layouts are those of ``ops_layout_examples.json`` (plates A, B, C, D, E, F
and 025A), run with ``ops_ph_secondary_channels`` left empty so that ``run_ops``
fills it. Plates D, F and 025A image GFP a second time in a later folder; until
item 1212c the fill named GFP, which moved the DAPI-GFP stack to the second
acquisition and left DAPI, A594 and AF750 without a file. A setting that
names GFP, such as one stored by hand, gives the same run as the empty one.

Each file of the synthetic well has its own brightness, so the measured mean
of a channel names the file it was read from.
"""
from __future__ import annotations

import json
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
from tests.test_ops_phenotype_run_v2 import SETTINGS, _placed
from tests.test_ops_register_default_path_1212 import _moving, models  # noqa: F401

SIZE = 160
CHANNELS = ("DAPI", "GFP", "A594", "AF750")
LEVEL = {"DAPI": 400, "GFP": 600, "A594": 800, "AF750": 1000}
#: Brightness of the files of the first and of the second folder.
FOLDER_GAIN = (1.0, 2.0)
SHIFTS = ((0, 0), (-6, 5))
DATA = os.path.join(os.path.dirname(__file__), "data", "ops_registration_1212",
                    "ops_layout_examples.json")
with open(DATA, encoding="utf-8") as _handle:
    LAYOUTS = [(plate, layout) for layout in json.load(_handle)["layouts"]
               for plate in layout["plates"] if plate in ("A", "B", "C", "D", "E", "F", "025A")]


def _field(site):
    """The planes of one field: nuclei in DAPI, whole cells in the others, a nuclear part in A594."""
    rng = np.random.default_rng(100 + site)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    planes = {name: np.zeros((SIZE, SIZE)) for name in CHANNELS}
    for cy in range(36, SIZE - 30, 30):
        for cx in range(36, SIZE - 30, 30):
            y, x = cy + int(rng.integers(-3, 4)), cx + int(rng.integers(-3, 4))
            distance = np.hypot(yy - y, xx - x)
            planes["DAPI"][distance < 4] = LEVEL["DAPI"]
            for name in ("GFP", "A594", "AF750"):
                planes[name][distance < 9] = LEVEL[name]
            planes["A594"][distance < 4] += 600
    return planes


def _write(root, folders):
    """The files of two fields; the files of the second folder are brighter and moved."""
    for number, (folder, tokens) in enumerate(folders.items()):
        (root / folder).mkdir(parents=True)
        for site in (0, 1):
            noise = np.random.default_rng([number, site])
            planes = {c: _moving(p * FOLDER_GAIN[number], SHIFTS[number]) + noise.normal(10, 1, p.shape)
                      for c, p in _field(site).items()}
            for token in tokens:
                channels = token.split("@")[0].split("-")
                image = np.stack([planes[c] for c in channels]).astype(np.uint16)
                tifffile.imwrite(
                    root / folder / f"20X_P_A1_{'-'.join(channels)}_Site-{site}.tif",
                    image if len(channels) > 1 else image[0])


def _run(root, layout, missing=(), **extra):
    """One ``run_ops`` of the layout, without the files ``missing``; returns the measured cells."""
    _write(root / "tiles", layout["folders"])
    for name in missing:
        (root / "tiles" / name).unlink()
    run = root / "run"
    run.mkdir()
    _placed(str(run / "measurements.db"))
    given = {k: v for k, v in layout["settings"].items() if k != "ops_ph_secondary_channels"}
    source = root / "tiles"
    if "ops_ph_acquisitions" not in given:
        source = source / next(iter(layout["folders"]))
    settings = {**SETTINGS, "dst_root": str(run), "phenotype_source": str(source),
                "ops_ph_channels": ",".join(CHANNELS), "ops_flatfield": "none",
                "ops_ph_segment_flatfield": False, **given, **extra}
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    return pd.read_parquet(ops_engine._ph_cells_path(str(run), "A1"))


def _gains(cells):
    """``channel -> brightness of the file it was read from``, over the level of the first folder."""
    out = {}
    for channel in CHANNELS:
        compartment = "nucleus" if channel == "DAPI" else "cytoplasm"
        values = cells[f"{compartment}_{channel.lower()}_mean_intensity"].to_numpy(float)
        assert np.isfinite(values).all(), channel
        out[channel] = round(float(np.median(values)) / LEVEL[channel], 1)
    return out


def _expected(layout):
    """The folder number each channel is measured from, read off the layout."""
    out = {}
    for number, tokens in enumerate(layout["folders"].values()):
        for token in tokens:
            if "@" not in token:
                names = token.split("-")
                out.update({c: FOLDER_GAIN[number] for c in names
                            if c not in out or len(names) == 1})
    return out


@pytest.mark.parametrize("plate,layout", LAYOUTS, ids=[
    f"{p}-{'reimage' if l['settings'].get('ops_ph_reimage_measure') else 'default'}"
    for p, l in LAYOUTS])
def test_a_run_measures_every_channel_from_the_right_acquisition(
        tmp_path, models, plate, layout):  # noqa: F811
    cells = _run(tmp_path, layout)
    assert len(cells) >= 2 * 16
    assert _gains(cells) == _expected(layout)


RE_IMAGED = [layout for plate, layout in LAYOUTS if plate == "D"]
BOTH = pytest.mark.parametrize("layout", RE_IMAGED, ids=["default", "reimage"])


@BOTH
def test_naming_the_reimaged_channel_gives_the_run_of_the_empty_setting(tmp_path, models, layout):  # noqa: F811
    named = _run(tmp_path / "named", layout, ops_ph_secondary_channels="GFP")
    empty = _run(tmp_path / "empty", layout)
    assert _gains(named) == _expected(layout)
    columns = [c for c in empty if c.endswith("_intensity")]
    pd.testing.assert_frame_equal(named[columns], empty[columns])


def _files(layout):
    """``token -> path`` of one site of a layout."""
    return {token: f"/plate/{folder}/{token.split('@')[0]}.tif"
            for folder, tokens in layout["folders"].items() for token in tokens}


@BOTH
def test_the_folder_decides_for_a_channel_in_both_acquisitions(layout):
    measured = bool(layout["settings"].get("ops_ph_reimage_measure"))
    again = "GFP" if measured else "GFP@1"
    files = _files(layout)
    primary, second = ops_engine._ph_split_files(files, ["GFP"])
    assert sorted(second) == [again] and sorted(primary) == ["A594", "AF750", "DAPI-GFP"]
    sources = ops_engine._ph_channel_sources(files, ["GFP"])
    assert sources["DAPI"] == ("/plate/DAPI-GFP-A594-AF750/DAPI-GFP.tif", 0)
    assert sources["GFP"] == (("/plate/GFP/GFP.tif", None) if measured
                              else ("/plate/DAPI-GFP-A594-AF750/DAPI-GFP.tif", 1))
    assert {"A594", "AF750"} <= set(sources)
    assert ops_engine._ph_secondary_pair(files, ["GFP"]) == ("GFP", again)
    assert ops_engine._ph_secondary_names(
        dict(layout["settings"], ops_ph_secondary_channels="gfp")) == (["GFP"] if measured else [])


def test_a_site_without_its_reimage_loses_only_that_channel():
    layout = RE_IMAGED[1]
    files = {t: p for t, p in _files(layout).items() if t != "GFP"}
    assert sorted(ops_engine._ph_channel_sources(files, ["GFP"])) == ["A594", "AF750", "DAPI"]


@pytest.mark.parametrize("folders,secondary,second", [
    ({"p1": ["DAPI-GFP", "A594"], "p2": ["A594@1", "AF750"]}, ["AF750"], ["A594@1", "AF750"]),
    ({"p1": ["DAPI-GFP"], "p2": ["A594", "AF750"]}, ["A594", "AF750"], ["A594", "AF750"]),
    ({"p1": ["DAPI-GFP"], "p2": ["DAPI-AF750"]}, ["AF750"], ["DAPI-AF750"]),
    ({"one": ["DAPI-GFP", "A594", "AF750"]}, ["AF750"], ["AF750"]),
], ids=["plate B", "plate C", "two stacks with DAPI", "one folder"])
def test_the_other_layouts_split_as_before(folders, secondary, second):
    files = _files({"folders": folders})
    assert sorted(ops_engine._ph_split_files(files, secondary)[1]) == second


def test_the_shift_columns_hold_the_file_the_channel_is_measured_from(monkeypatch):
    table = pd.DataFrame([dict(
        token=token, site=0, dy=dy, dx=0.0, fallback=0, raw_dy=dy, raw_dx=0.0, ncc_after=0.9,
        ncc_applied=0.9, fit_dy=0.0, fit_dx=0.0, fit_residual=0.0)
        for token, dy in (("DAPI-GFP", 1.0), ("GFP", 7.0), ("GFP@1", 9.0))])
    written = {}
    monkeypatch.setattr(ops_engine, "_ph_store_secondary",
                        lambda db, plate, well, rows, found, *a: written.update(found))
    for tokens, expected in ((("DAPI-GFP", "GFP"), "GFP"), (("DAPI-GFP", "GFP@1"), None)):
        written.clear()
        out = ops_engine._ph_register_secondary_columns(
            "db", "P", "A1", None, table[table["token"].isin(tokens)], ["GFP"], {"DAPI-GFP"})
        assert out == {"token": expected, "fields": int(expected is not None)}
        assert [v["dy"] for v in written.values()] == ([7] if expected else [])


def test_the_older_registration_puts_a_measured_reimage_on_the_stack(tmp_path, models):  # noqa: F811
    """``ops_ph_register_files 'none'`` with a phase correlation: GFP against GFP, at the known shift."""
    cells = _run(tmp_path, RE_IMAGED[1], ops_ph_secondary_channels="GFP",
                 ops_ph_register_files="none", ops_ph_secondary_window=SIZE,
                 ops_ph_secondary_registration="phase_correlation")
    assert _gains(cells) == _expected(RE_IMAGED[1])
    rows = read_table(str(tmp_path / "run" / "measurements.db"), "ops_phenotype")
    assert set(zip(rows["secondary_dy"], rows["secondary_dx"])) == {SHIFTS[1]}


@pytest.mark.parametrize("site", [0, 1])
def test_a_field_without_its_measured_reimage_is_left_out_and_listed(tmp_path, models, site):  # noqa: F811
    """The GFP plane of the stack never stands in for a missing re-image file."""
    missing = [f"GFP/20X_P_A1_GFP_Site-{site}.tif"]
    cells = _run(tmp_path, RE_IMAGED[1], missing, ops_max_failed_field_share=0.5)
    assert set(cells["site"]) == {1 - site}
    assert _gains(cells) == _expected(RE_IMAGED[1])
    run = tmp_path / "run"
    report = json.loads((run / "A1" / "ops_report.json").read_text())
    assert [r["site"] for r in report["raw_exclusions"]] == [site]
    hits = [r for r in report["failed_fields"] if r["phase"] == "ph_segment"]
    assert [(r["site"], r["kind"]) for r in hits] == [(site, "absent")]
    rows = read_table(str(run / "measurements.db"), "ops_field_exclusions")
    assert set(rows["site"]) == {site} and set(rows["kind"]) == {"absent"}
    assert rows["reason"].str.contains("no GFP re-image file").all()


def test_a_missing_measured_reimage_counts_toward_the_failed_share(tmp_path, models):  # noqa: F811
    with pytest.raises(ValueError, match="above ops_max_failed_field_share 0.01"):
        _run(tmp_path, RE_IMAGED[1], ["GFP/20X_P_A1_GFP_Site-1.tif"])


def test_a_missing_registered_reimage_does_not_cost_the_field(tmp_path, models):  # noqa: F811
    """By default the re-image is only registered, so the stack field is measured without it."""
    cells = _run(tmp_path, RE_IMAGED[0], ["GFP/20X_P_A1_GFP_Site-1.tif"])
    assert set(cells["site"]) == {0, 1}
    assert _gains(cells) == _expected(RE_IMAGED[0])


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
