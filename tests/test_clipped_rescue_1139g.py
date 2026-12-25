"""Item 1139g: a rescued cell clipped past the measured cut is not a fragment.

A seam rescue (item 1139) keeps only ``cell & ~taken``: the pixels of the
nearest field no other cell holds. On Home plate A A1 the median rescue
lost 3.3 % of its area, the worst 49 %, and 28 lost more than 30 %, so
they were measured as fragments. ``tools/clipped_rescue_bias_1139g.py``
measured where the clip biases the core features more than measuring the
same cell in another field does (``ops_rescue_max_clipped``; maintainer
decision c: the default None demotes nothing, 0.05 is the unvalidated
20-cell pilot value these tests set explicitly). Past it, a
rescue whose unclipped mask overlaps no owned pixel of the nearest field is
measured from the unclipped mask (``rescue_unclipped``); otherwise the cell
stays missed, ``rescue_failed`` ``'clipped_rescue'``. Every rescue records
``rescue_clipped_fraction``.

Synthetic seam (fields 0 and 1, centres x 100 and 220): a cell M whole in
field 0 at x 176 (nearer field 1, which missed it), and in field 1 a
neighbour that covers part of where M lands.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.test_seam_relink_1139c import NORMAL, _obj, _run

M = _obj((0,), [(100.0, 176.0, 18)], [(100.0, 176.0, 5)])


#: The pilot cut of item 1139g, set explicitly (the default is None).
CUT = 0.05


def _dry(tmp_path, objects, cut=CUT):
    """The dry-run owner table and well report of ``objects``; ``cut`` is
    ``ops_rescue_max_clipped``."""
    root = tmp_path / "run"
    root.mkdir()
    _run(root, NORMAL + objects)
    tables = []
    keep = ops_engine._ph_cross_field_table

    def capture(*args, **kwargs):
        """Keep the table."""
        tables.append(keep(*args, **kwargs))
        return tables[-1]

    ops_engine._ph_cross_field_table = capture
    try:
        result = ops_engine.reown_cross_field(
            str(root), dry_run=True, settings={"ops_rescue_max_clipped": cut})
    finally:
        ops_engine._ph_cross_field_table = keep
    return tables[-1], result["wells"][0]


def _m(table):
    """The rows of M's physical cell."""
    copy = table[(table["site"] == 0) & (table["label"] == len(NORMAL) + 1)]
    return table[table["component"] == copy["component"].iloc[0]]


def test_a_slightly_clipped_rescue_is_measured_clipped(tmp_path):
    owned = _obj((1,), [(100.0, 210.0, 18)], [(100.0, 210.0, 5)])
    table, well = _dry(tmp_path, [M, owned])
    mine = _m(table)
    fraction = float(mine["rescue_clipped_fraction"].iloc[0])
    assert 0 < fraction < CUT
    assert set(mine["owner_status"]) == {"rescued"}
    assert not mine["rescue_unclipped"].any()
    owner = mine[mine["is_owner"]]
    assert owner["site"].tolist() == [1]
    full = np.sum(np.hypot(*np.mgrid[-18:19, -18:19]) <= 18)
    assert float(owner["area"].iloc[0]) == pytest.approx(
        full * (1 - fraction), abs=3)


def test_past_the_cut_on_an_owned_cell_the_cell_stays_missed(tmp_path):
    owned = _obj((1,), [(100.0, 194.0, 18)], [(100.0, 207.0, 5)])
    table, well = _dry(tmp_path, [M, owned])
    mine = _m(table)
    assert float(mine["rescue_clipped_fraction"].iloc[0]) > \
        CUT
    assert set(mine["owner_status"]) == {"nearest_missed"}
    assert set(mine["rescue_failed"]) == {"clipped_rescue"}
    assert well["clipped_rescue"] == 1
    assert well["still_missed_reasons"] == {"clipped_rescue": 1}
    assert ops_engine._ph_owned_farther(table).empty


def test_past_the_cut_on_unowned_pixels_the_unclipped_mask_is_measured(
        tmp_path):
    neighbour = _obj((0, 1), {0: [(100.0, 146.0, 6)],
                              1: [(100.0, 146.0, 27)]},
                     [(100.0, 146.0, 5)])
    table, well = _dry(tmp_path, [M, neighbour])
    there = table[(table["site"] == 1)]
    big = there[there["well_x"].between(140, 152)]
    assert not big["is_owner"].any(), "the neighbour is owned in field 0"
    mine = _m(table)
    assert float(mine["rescue_clipped_fraction"].iloc[0]) > \
        CUT
    assert set(mine["owner_status"]) == {"rescued"}
    assert mine["rescue_unclipped"].all()
    owner = mine[mine["is_owner"]]
    full = np.pi * 18 ** 2
    assert float(owner["area"].iloc[0]) == pytest.approx(full, rel=0.05)
    assert well["rescued_unclipped"] == 1


@pytest.mark.parametrize("case", ["owned", "unowned"])
def test_the_default_cut_demotes_nothing(tmp_path, case):
    """None (the default): past the pilot cut the rescue stays a rescue,
    clipped, and its clipped share is still recorded."""
    other = (_obj((1,), [(100.0, 194.0, 18)], [(100.0, 207.0, 5)])
             if case == "owned" else
             _obj((0, 1), {0: [(100.0, 146.0, 6)], 1: [(100.0, 146.0, 27)]},
                  [(100.0, 146.0, 5)]))
    table, well = _dry(tmp_path, [M, other], cut=None)
    mine = _m(table)
    fraction = float(mine["rescue_clipped_fraction"].iloc[0])
    assert fraction > CUT
    assert set(mine["owner_status"]) == {"rescued"}
    assert not mine["rescue_unclipped"].any()
    assert mine["rescue_failed"].isna().all()
    assert well["clipped_rescue"] == 0 and well["rescued_unclipped"] == 0
    full = np.sum(np.hypot(*np.mgrid[-18:19, -18:19]) <= 18)
    owner = mine[mine["is_owner"]]
    assert float(owner["area"].iloc[0]) == pytest.approx(
        full * (1 - fraction), abs=3)


def test_the_cut_is_checked():
    assert ops_engine._ph_rescue_max_clipped({}) is None
    assert ops_engine._ph_rescue_max_clipped(
        {"ops_rescue_max_clipped": 0.05}) == 0.05
    with pytest.raises(ValueError, match="ops_rescue_max_clipped"):
        ops_engine._ph_rescue_max_clipped({"ops_rescue_max_clipped": 1.5})


def test_cells_not_rescued_record_no_clip(tmp_path):
    table, _well = _dry(tmp_path, [])
    assert table["rescue_clipped_fraction"].isna().all()
    assert not table["rescue_unclipped"].any()


def _tool():
    """``tools/clipped_rescue_bias_1139g.py`` as a module."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "bias_1139g", Path(__file__).parents[1] / "tools"
        / "clipped_rescue_bias_1139g.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_tool_clips_the_asked_share_and_finds_the_crossing():
    tool = _tool()
    yy, xx = np.mgrid[:60, :60]
    disk = np.hypot(yy - 30, xx - 30) <= 20
    for fraction in (0.1, 0.3, 0.5):
        kept, _cut = tool.half_plane_clip(disk, fraction, 0.7)
        assert 1 - kept.sum() / disk.sum() == pytest.approx(fraction, abs=0.02)
    errors = tool.cell_error([[100.0, 1.0, 5.0]], [[90.0, 1.0, 5.5]])
    assert errors[0] == pytest.approx(np.median([10 / 95, 0.0, 0.5 / 5.25]))
    import pandas as pd

    points = pd.DataFrame({"clipped_fraction": [0.05, 0.1, 0.2, 0.3],
                           "error": [0.02, 0.04, 0.08, 0.12]})
    rows, cut = tool.find_cut(points, 0.06,
                              np.array([0.0, 0.075, 0.15, 0.25, 1.0]))
    assert [r["cells"] for r in rows] == [1, 1, 1, 1]
    assert cut == pytest.approx(0.15)


def test_the_tool_reads_cells_from_the_store_and_the_copies_it_lacks(tmp_path):
    import pandas as pd

    from spacr import store

    tool = _tool()
    run = tmp_path / "run"
    run.mkdir()
    store.write_table(str(run), "cell", pd.DataFrame({
        "plate": "P1", "well": "A1", "fieldID": ["f0", "f1"],
        "object_label": [1, 2], "object_key": [1, 2],
        "cell_area": [100.0, 90.0]}), plate="P1", well="A1")
    store.register(str(run))
    pd.DataFrame({"site": [0, 1, 0], "label": [1, 2, 7],
                  "cell_area": [555.0, 555.0, 80.0],
                  "rescue_source_field": pd.array([None, 0, None], "Int64"),
                  "rescue_source_label": pd.array([None, 7, None], "Int64")}
                 ).to_parquet(ops_engine._ph_cells_path(str(run), "A1"))
    cells, sources = tool.read_cells(str(run), "A1", "P1")
    assert sources == {"store": 2, "per_copy_table": 1, "rescued_table": 0,
                       "rescued_in_store": 0}
    rows = cells.set_index(["site", "label"])
    assert rows.loc[(0, 1), "cell_area"] == 100.0, "the store wins"
    assert rows.loc[(0, 7), "cell_area"] == 80.0, "a copy the store lacks"
    assert int(rows.loc[(1, 2), "rescue_source_label"]) == 7


def test_simulate_reads_each_sampled_field_once_without_a_stage(tmp_path,
                                                                monkeypatch):
    from tests.seam_well_1139d import build

    tool = _tool()
    root = tmp_path / "run"
    settings = build(root, rows=1, cols=2, side=300, step=240)[0]
    channels = ops_engine._ph_channels(settings)
    reads = []

    def read_field(files, wanted, unreadable, secondary=None):
        """A synthetic stack, counted."""
        reads.append(files["tile"])
        rng = np.random.default_rng(len(reads))
        return rng.uniform(100, 200, (300, 300, len(wanted))).astype(
            np.float32)

    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda s, d, w: {0: {"tile": "a"}, 1: {"tile": "b"}})
    monkeypatch.setattr(ops_engine, "_ph_read_field", read_field)
    work = tmp_path / "work"
    work.mkdir()
    points, columns = tool.simulate(str(root), "A1", "P1", settings, None,
                                    per_field=6, seed=0, workdir=str(work),
                                    fields=1)
    assert len(reads) == 1
    assert "cell_area" in columns and len(points)
    by_set = points.groupby("fraction_set")["clipped_fraction"].median()
    assert by_set.loc[0.3] == pytest.approx(0.3, abs=0.06)
    assert not list(work.glob("*.npy")), "the read stack is removed"
    assert channels


#: The other cell of each pilot case: slightly clipped, past the cut on an
#: owned cell, past the cut on unowned pixels.
_CASES = {
    "slight": _obj((1,), [(100.0, 210.0, 18)], [(100.0, 210.0, 5)]),
    "owned": _obj((1,), [(100.0, 194.0, 18)], [(100.0, 207.0, 5)]),
    "unowned": _obj((0, 1), {0: [(100.0, 146.0, 6)], 1: [(100.0, 146.0, 27)]},
                    [(100.0, 146.0, 5)]),
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_the_pilot_cut_reproduces_the_hard_coded_cut_exactly(tmp_path, name):
    """ops_rescue_max_clipped 0.05 gives the owner table and counts the
    hard-coded _RESCUE_MAX_CLIPPED = 0.05 gave (tests/data/clipped_1139g,
    written by ws-1139h dfb7569c4e before the setting)."""
    import json
    from pathlib import Path

    import pandas as pd

    data = Path(__file__).parent / "data" / "clipped_1139g"
    table, well = _dry(tmp_path, [M, _CASES[name]], cut=0.05)
    # Item 1181 added the rescue_biased flag (column and count) after the
    # golden was written, item 1253 the shape of a rescued cell; both only
    # flag, so the rest is unchanged.
    table = table.drop(columns=["rescue_biased", *ops_engine._PH_RESCUE_SHAPE])
    table.to_parquet(tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "t.parquet"),
                                  pd.read_parquet(data / f"{name}.parquet"))
    well = {k: v for k, v in well.items() if k not in ("table", "rescue_biased", "rescue_degenerate")}
    assert json.loads(json.dumps(well, sort_keys=True, default=str)) == \
        json.loads((data / f"{name}.json").read_text())


# --- item 1139i: the rescued table, and a per-copy table read in a stream ---

def _synthetic_run(root, filler=0, extra_columns=0, store_first=False):
    """A run folder with an owner table (2 copy pairs, 2 rescues), the
    rescued table holding the rescues and a per-copy table of the other
    copies plus ``filler`` cells no one needs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    channel = ["cell_area", "cell_perimeter", "cell_solidity",
               "cell_eccentricity", "cell_dapi_mean_intensity",
               "cell_dapi_integrated_intensity"]
    # whole cells (site, label): pair 1 = (0,1)+(1,1); pair 2 = (0,2)+(1,2)
    owners = pd.DataFrame({
        "plate": "P1", "component": [1, 1, 2, 2, 3, 4],
        "site": [0, 1, 0, 1, 2, 3], "label": [1, 1, 2, 2, 5, 6],
        "touches_field_edge": [False] * 6,
        "rescue_source_field": pd.array([None, None, None, None, 0, 1],
                                        "Int64")})
    owners.to_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))

    def features(area):
        """The core features of a cell of ``area``."""
        return {"cell_area": area, "cell_perimeter": area ** 0.5,
                "cell_solidity": 0.9, "cell_eccentricity": 0.5,
                "cell_dapi_mean_intensity": 10.0,
                "cell_dapi_integrated_intensity": 10.0 * area}

    copies = pd.DataFrame([
        {"site": 0, "label": 1, **features(100.0)},
        {"site": 1, "label": 1, **features(104.0)},
        {"site": 0, "label": 2, **features(200.0)},
        {"site": 1, "label": 2, **features(196.0)},
        {"site": 0, "label": 7, **features(300.0)},
        {"site": 1, "label": 8, **features(400.0)},
    ])
    rescued = pd.DataFrame([
        {"site": 2, "label": 5, **features(240.0),
         "owner_status": "rescued", "rescue_source_field": 0,
         "rescue_source_label": 7, "rescue_clipped_fraction": 0.2},
        {"site": 3, "label": 6, **features(380.0),
         "owner_status": "rescued", "rescue_source_field": 1,
         "rescue_source_label": 8, "rescue_clipped_fraction": 0.05}])
    rescued.to_parquet(ops_engine._ph_rescued_path(str(root), "A1"))
    path = ops_engine._ph_cells_path(str(root), "A1")
    names = list(copies.columns) + [f"pad_{i}" for i in range(extra_columns)]
    schema = pa.schema([(n, pa.int64() if n in ("site", "label")
                         else pa.float64()) for n in names])
    rng = np.random.default_rng(0)
    with pq.ParquetWriter(path, schema) as writer:
        def write(frame):
            """Append a frame as one row group."""
            for n in names:
                if n not in frame:
                    frame[n] = rng.random(len(frame))
            writer.write_table(pa.Table.from_pandas(frame[names],
                                                    schema=schema))
        write(copies.copy())
        left = filler
        while left > 0:
            n = min(left, 50000)
            start = filler - left
            frame = pd.DataFrame({"site": 10 + start // 1000,
                                  "label": np.arange(start, start + n) + 1000})
            frame["site"] = 10 + np.arange(start, start + n) // 1000
            frame["label"] = np.arange(start, start + n) % 1000 + 1
            for n_ in names:
                if n_ not in frame:
                    frame[n_] = rng.random(len(frame))
            writer.write_table(pa.Table.from_pandas(frame[names],
                                                    schema=schema))
            left -= n
    return str(root)


def test_the_tool_finds_the_rescues_and_their_clipped_fraction(tmp_path):
    tool = _tool()
    run = _synthetic_run(tmp_path / "run")
    pairs = tool.yardstick_pairs(run, "A1")
    cells, sources = tool.read_cells(run, "A1", "P1", ["dapi"],
                                     keys=tool.pair_keys(pairs))
    assert sources["rescued_table"] == 2 and sources["store"] == 0
    columns = tool.core_columns(cells.columns, ["dapi"])
    real = tool.real_rescues(run, "A1", cells, columns, None)
    assert sorted(real["clipped_fraction"]) == [0.05, 0.2]
    assert len(tool.yardstick(run, "A1", cells, columns, pairs)) == 2
    # the run's own fraction beats the CSV's; the CSV filters the rows
    listing = tmp_path / "list.csv"
    listing.write_text("site,label,clipped_fraction\n2,5,0.9\n")
    one = tool.real_rescues(run, "A1", cells, columns, str(listing))
    assert one["site"].tolist() == [2]
    assert one["clipped_fraction"].tolist() == [0.2]


def test_the_cut_runs_end_to_end_from_the_rescued_table(tmp_path):
    import json

    tool = _tool()
    run = _synthetic_run(tmp_path / "run")
    out = tmp_path / "out"
    assert tool.main([run, "--well", "A1", "--out", str(out)]) == 0
    summary = json.loads((out / "clipped_bias.json").read_text())
    assert summary["rescued"]["cells"] == 2
    assert summary["cell_rows"]["rescued_table"] == 2
    assert summary["copy_pairs"] == 2


def test_a_rescue_the_store_holds_takes_its_provenance_from_the_table(tmp_path):
    import pandas as pd

    from spacr import store

    tool = _tool()
    run = _synthetic_run(tmp_path / "run")
    store.write_table(run, "cell", pd.DataFrame({
        "plate": "P1", "well": "A1", "fieldID": ["f0", "f1", "f2"],
        "object_label": [1, 1, 5], "object_key": [1, 2, 3],
        "cell_area": [100.0, 104.0, 240.0]}), plate="P1", well="A1")
    store.register(run)
    cells, sources = tool.read_cells(run, "A1", "P1", ["dapi"])
    rows = cells.set_index(["site", "label"])
    assert rows.loc[(2, 5), "rescue_clipped_fraction"] == 0.2
    assert int(rows.loc[(2, 5), "rescue_source_label"]) == 7
    assert sources["store"] == 3 and sources["rescued_table"] == 1
    # the store already held one rescued copy; its provenance came from the table
    assert sources["rescued_in_store"] == 1
    assert rows.index.is_unique


_PEAK = """
import json, resource, sys
import numpy as np
sys.path.insert(0, {repo!r})
sys.path.insert(0, {here!r})
from test_clipped_rescue_1139g import _tool
tool = _tool()
def rss():
    return int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**20
import spacr.store, spacr.ops_engine
pairs = tool.yardstick_pairs({run!r}, "A1")
base = rss()
import threading, time
top = [base]
done = threading.Event()
def watch():
    while not done.is_set():
        top[0] = max(top[0], rss())
        time.sleep(0.002)
thread = threading.Thread(target=watch)
thread.start()
cells, sources = tool.read_cells({run!r}, 'A1', 'P1', ['dapi'],
                                 keys=tool.pair_keys(pairs))
done.set()
thread.join()
peak = top[0]
print(json.dumps({{"delta_mb": peak - base, "rows": len(cells),
                   "sources": sources}}))
"""


def _peak(run):
    """Peak RSS growth (MB) of read_cells on ``run``, in a fresh process."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}
    code = _PEAK.format(repo=str(Path(__file__).parents[1]),
                        here=str(Path(__file__).parent), run=str(run))
    done = subprocess.run([sys.executable, "-c", code], env=env,
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_peak_memory_does_not_scale_with_the_per_copy_table(tmp_path):
    small = _synthetic_run(tmp_path / "small", filler=200_000,
                           extra_columns=40)
    large = _synthetic_run(tmp_path / "large", filler=800_000,
                           extra_columns=40)
    a, b = _peak(small), _peak(large)
    print(f"peak growth: 200k rows {a['delta_mb']:.0f} MB, "
          f"800k rows {b['delta_mb']:.0f} MB")
    assert a["rows"] == b["rows"] == 8, "the filler cells are not kept"
    # the needed columns of the whole 800k-row table alone are 800k x 8 x 8 B
    # = 38 MB more than the 200k one; a stream stays within a row group.
    # The bound is half of that full-read growth, so a whole-table read fails
    # while allocator differences between library versions (11 MB growth on
    # the minimum-dependency stack) pass.
    full_read_growth_mb = (800_000 - 200_000) * 8 * 8 / 1e6
    assert b["delta_mb"] - a["delta_mb"] < full_read_growth_mb / 2


def test_the_legend_shows_solid_swatches_1139j():
    """1139j: the scatter legend markers are drawn opaque and enlarged."""
    import inspect

    src = inspect.getsource(_tool())
    assert "markerscale=4" in src and "handle.set_alpha(1)" in src
