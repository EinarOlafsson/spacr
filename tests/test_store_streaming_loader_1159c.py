"""Item 1159c: the streaming store loader gives the in-RAM loader's profiles bit for bit, in flat memory.

A synthetic spaCR store (3 wells, several Parquet parts per well, float64,
float32 and integer feature columns, gaps, infinities, constant columns,
mitotic cells to filter, non-targeting controls) is read two ways:

* in RAM: ``spacr.store.read_frame`` of each well whole, the state filter,
  ``to_numpy(numpy.float32)`` and the labels of ``ops_tvn._label_controls``;
* streamed: ``ops_tvn.stream_store_wells`` into per-well ``.npy`` memory maps.

Both go through ``cells_to_profiles(clean=True)``; identity is max abs diff 0
and equal content md5 (hash_pandas_object), as in the paper's REFERENCE.md.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn
from spacr import store as spacr_store

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE = {"pca": "brieflow", "tvn": "brieflow", "agg": "gene_trim", "nt": "pseudo"}
FEATURES = [f"f{j:03d}" for j in range(60)]


def content_md5(df: pd.DataFrame) -> str:
    """The content md5 of REFERENCE.md."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def make_store(folder, cells=(6000, 6500, 7000), parts=3, seed=3):
    """A store project with ``cells`` rows per well, each well written as ``parts`` Parquet parts."""
    rng = np.random.default_rng(seed)
    genes = [f"G{g:03d}" for g in range(60)]
    guides = [(f"{g}_{k}", g) for g in genes for k in range(4)]
    controls = [f"ntg{k:02d}" for k in range(16)]
    guides += [(c, f"nontargeting_{c}") for c in controls]
    loadings = rng.standard_normal((12, len(FEATURES)))
    effect = {g: rng.standard_normal(12) * 0.7 for g in genes}
    for w, n in enumerate(cells):
        pick = rng.integers(0, len(guides), n)
        gene = np.array([guides[i][1] for i in pick])
        latent = rng.standard_normal((n, 12)) + np.stack([effect.get(g, np.zeros(12)) for g in gene])
        x = latent @ loadings + 0.3 * rng.standard_normal((n, len(FEATURES))) + 0.2 * w
        x[:, 4] = 2.5                                   # constant
        x[rng.random(n) < 0.08, 9] = np.nan             # above 5 % missing
        x[rng.random(n) < 0.02, 11] = np.inf            # infinities
        x[rng.random((n, len(FEATURES))) < 0.002] = np.nan
        frame = pd.DataFrame({"gene": gene, "sgRNA": [guides[i][0] for i in pick],
                              "mitotic": rng.random(n) < 0.07})
        for j, name in enumerate(FEATURES):
            if j % 3 == 1:
                frame[name] = x[:, j].astype(np.float32)
            elif j % 7 == 2:
                frame[name] = np.nan_to_num(x[:, j] * 100, nan=0, posinf=0).astype(np.int64)
            else:
                frame[name] = x[:, j]
        for k, rows in enumerate(np.array_split(np.arange(n), parts)):
            spacr_store.write_table(str(folder), "cells", frame.iloc[rows].reset_index(drop=True), plate="P1",
                                    well=f"A{w + 1}", sort_by=(), row_group_rows=1000)
    spacr_store.register(str(folder))
    return controls


def in_ram_wells(project, nonfinite_to_nan=False):
    """Each well read whole by the store reader: the in-RAM loader path."""
    values, metas = [], []
    for plate, well in ops_tvn.store_well_parts(project, "cells"):
        frame = spacr_store.read_frame(project, table="cells", columns=["gene", "sgRNA", "mitotic"] + FEATURES,
                                       where={"plate": plate, "well": well})
        frame = frame[~frame["mitotic"].to_numpy(bool)].reset_index(drop=True)
        x = frame[FEATURES].to_numpy(np.float32)
        if nonfinite_to_nan:
            x[~np.isfinite(x)] = np.nan
        values.append(x)
        metas.append(ops_tvn._label_controls(pd.DataFrame({
            "plate": plate, "well": well, "gene_symbol_0": frame["gene"].astype(str).to_numpy(),
            "cell_barcode_0": frame["sgRNA"].astype(str).to_numpy()}), "nontargeting"))
    return values, metas


def profiles(values, metas, controls, **kw):
    return ops_tvn.cells_to_profiles(values, metas, ops_tvn.profile_recipe(RECIPE), whiten_epsilon=0.0,
                                     control_guides=controls, min_cells=10, clean=True, **kw)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("store")
    return str(folder), make_store(folder)


def test_streamed_wells_equal_the_in_ram_read(project, tmp_path):
    folder, controls = project
    ram, ram_metas = in_ram_wells(folder)
    values, metas, record = ops_tvn.stream_store_wells(
        folder, FEATURES, str(tmp_path / "wells"), row_filter=lambda f: ~f["mitotic"].to_numpy(bool),
        filter_columns=["mitotic"], row_block=777)
    assert record["wells"] == [["P1", "A1"], ["P1", "A2"], ["P1", "A3"]]
    assert all(isinstance(v, np.memmap) and v.dtype == np.float32 and v.mode == "r" for v in values)
    for a, b, ma, mb in zip(ram, values, ram_metas, metas):
        assert a.shape == b.shape and a.tobytes() == np.asarray(b).tobytes()
        pd.testing.assert_frame_equal(ma.astype(str), mb.astype(str))
    assert [len(m) for m in metas] == record["cells"]


def test_streamed_profiles_are_md5_identical_to_the_in_ram_loader(project, tmp_path):
    folder, controls = project
    ram, ram_metas = in_ram_wells(folder)
    genes_a, guides_a, info_a = profiles(ram, ram_metas, controls)
    values, metas, _ = ops_tvn.stream_store_wells(
        folder, FEATURES, str(tmp_path / "wells"), row_filter=lambda f: ~f["mitotic"].to_numpy(bool),
        filter_columns=["mitotic"])
    genes_b, guides_b, info_b = profiles(values, metas, controls, scratch_dir=str(tmp_path / "scratch"))
    assert info_a["mode"] == "in_memory" and info_b["mode"] == "out_of_core" and info_b["embedding_on_disk"]
    assert info_a["clean"]["columns_kept"] == info_b["clean"]["columns_kept"]
    for a, b in ((genes_a, genes_b), (guides_a, guides_b)):
        assert a.shape == b.shape and list(a.columns) == list(b.columns)
        pcs = [c for c in a.columns if str(c).startswith("PC_")]
        assert float(np.abs(a[pcs].to_numpy(np.float64) - b[pcs].to_numpy(np.float64)).max()) == 0.0
        assert content_md5(a) == content_md5(b)
    assert os.listdir(tmp_path / "scratch") == []


def test_a_missing_column_is_named(project, tmp_path):
    folder, _ = project
    with pytest.raises(ValueError, match=r"has no column \['no_such_feature'\]"):
        ops_tvn.stream_store_wells(folder, FEATURES[:3] + ["no_such_feature"], str(tmp_path / "w"))
    with pytest.raises(ValueError, match="no part for well"):
        ops_tvn.store_well_parts(folder, "cells", wells=["H12"])


def test_profile_cell_tables_out_of_core_streams_the_cell_tables(tmp_path):
    """With ops_profile_out_of_core the cell tables are streamed and cleaned over the plate."""
    rng = np.random.default_rng(11)
    cells = tmp_path / "cells"
    cells.mkdir()
    genes = [f"G{g:02d}" for g in range(30)]
    guides = [(f"{g}_{k}", g) for g in genes for k in range(3)] + [(f"ntg{k}", f"nontargeting_ntg{k}")
                                                                    for k in range(10)]
    loadings = rng.standard_normal((8, 40))
    for w in ("A1", "A2"):
        n = 3000
        pick = rng.integers(0, len(guides), n)
        x = rng.standard_normal((n, 8)) @ loadings + 0.2 * rng.standard_normal((n, 40))
        x[rng.random(n) < 0.01, 3] = np.inf
        frame = pd.DataFrame(x, columns=[f"cell_ph_feat_{j}" for j in range(40)])
        frame.insert(0, "mitotic", rng.random(n) < 0.05)
        frame.insert(0, "gene", [guides[i][1] for i in pick])
        frame.insert(0, "sgRNA", [guides[i][0] for i in pick])
        frame.insert(0, "well", w)
        frame.to_parquet(cells / f"raw_{w}.parquet", row_group_size=700)
    settings = {"ops_profile_cells": str(cells), "plate": "P1", "ops_tvn_whiten_epsilon": 0.0,
                "ops_profile_recipe": RECIPE, "ops_profile_out_of_core": True,
                "ops_profile_scratch_dir": str(tmp_path / "scratch")}
    from spacr.ops_engine import _ph_feature_columns
    from spacr.tabular import table_columns

    features = _ph_feature_columns(table_columns(str(cells / "raw_A1.parquet"), canonicalise=False))
    if not features:
        pytest.skip("the cell-table feature columns use another naming here")
    genes_s, guides_s, info = ops_tvn.profile_cell_tables(settings)
    assert info["loader"] == "streamed" and info["mode"] == "out_of_core" and "clean" in info
    # the same rows read whole and cleaned in memory give the same profiles
    values, metas, controls = [], [], set()
    for w in ("A1", "A2"):
        frame = pd.read_parquet(cells / f"raw_{w}.parquet")
        controls |= set(frame.sgRNA[frame.gene.str.startswith("nontargeting")])
        frame = frame[~frame.mitotic.to_numpy(bool)].reset_index(drop=True)
        x = frame[features].to_numpy(np.float32)
        x[~np.isfinite(x)] = np.nan
        values.append(x)
        metas.append(ops_tvn._label_controls(pd.DataFrame({
            "plate": "P1", "well": w, "gene_symbol_0": frame.gene.astype(str).to_numpy(),
            "cell_barcode_0": frame.sgRNA.astype(str).to_numpy()}), "nontargeting"))
    genes_r, guides_r, _ = profiles(values, metas, sorted(controls))
    assert content_md5(genes_s) == content_md5(genes_r) and content_md5(guides_s) == content_md5(guides_r)
    assert not os.listdir(tmp_path / "scratch")


_PEAK = textwrap.dedent('''
    import json, sys, numpy as np, pandas as pd
    from spacr import ops_tvn
    folder, out = sys.argv[1], sys.argv[2]
    def anon():
        with open("/proc/self/status") as h:
            return next(int(l.split()[1]) for l in h if l.startswith("RssAnon:")) * 1024
    features = ["f%03d" % j for j in range(400)]
    warm = ops_tvn.stream_store_wells({('P', 'W'): [folder]}, features, out + "_warm", row_filter=lambda f: np.arange(len(f)) < 10)
    base = anon()
    top = [base]
    import threading, time
    stop = []
    def watch():
        while not stop:
            top[0] = max(top[0], anon())
            time.sleep(0.002)
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    values, metas, record = ops_tvn.stream_store_wells({('P', 'W'): [folder]}, features, out)
    stop.append(1)
    t.join()
    print(json.dumps({"cells": int(sum(record["cells"])), "peak": top[0] - base}))
''')


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
def test_memory_does_not_grow_with_the_well(tmp_path):
    """Anonymous memory while streaming one well of 24,000 and one of 120,000 cells x 400 columns.

    The first call (a few rows) warms the imports and the Arrow memory pool, so the
    reading is what one well costs; the larger well is five times the smaller.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    peaks = {}
    for n in (24000, 120000):
        part = tmp_path / f"n{n}" / "part-0.parquet"
        part.parent.mkdir()
        rng = np.random.default_rng(n)
        writer = None
        for a in range(0, n, 4000):
            block = {"gene": np.full(4000, "G1"), "sgRNA": np.full(4000, "G1_1")}
            block.update({f"f{j:03d}": rng.standard_normal(4000) for j in range(400)})
            table = pa.table(block)
            writer = writer or pq.ParquetWriter(str(part), table.schema)
            writer.write_table(table, row_group_size=4000)
        writer.close()
        # a {(plate, well): [parts]} mapping is a source too; a store project only lists its parts
        script = tmp_path / "peak.py"
        script.write_text(_PEAK)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "PYTHONPATH": os.pathsep.join([REPO, os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([sys.executable, str(script), str(part), str(tmp_path / f"out{n}")],
                              capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr[-3000:]
        import json

        peaks[n] = json.loads(done.stdout.strip().splitlines()[-1])["peak"]
    small, large = peaks[24000], peaks[120000]
    whole_well = 120000 * 400 * 4
    print(f"peak anonymous growth: 24k cells {small / 2**20:.1f} MB, 120k cells {large / 2**20:.1f} MB; "
          f"the 120k well is {whole_well / 2**20:.1f} MB")
    assert large - small < 0.1 * (whole_well - 24000 * 400 * 4)
    assert large < 0.3 * whole_well
