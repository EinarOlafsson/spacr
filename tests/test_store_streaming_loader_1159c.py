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
                              "mitotic": rng.random(n) < 0.07, "site": np.arange(n) % 9,
                              "label": np.arange(n) // 9 + 1,
                              "nucleus_dapi_mean_intensity": rng.lognormal(3.0, 0.3, n),
                              "nucleus_area": rng.normal(400, 60, n)})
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
        x = frame[FEATURES].to_numpy(np.float32, copy=True)
        if nonfinite_to_nan:
            x[~np.isfinite(x)] = np.nan
        values.append(x)
        metas.append(ops_tvn._label_controls(pd.DataFrame({
            "plate": plate, "well": well, "gene_symbol_0": frame["gene"].astype(str).to_numpy(),
            "cell_barcode_0": frame["sgRNA"].astype(str).to_numpy()}), "nontargeting", "well"))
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


def cell_tables(folder):
    """Two raw_<well>.parquet cell tables with gaps, infinities and mitotic cells."""
    rng = np.random.default_rng(11)
    folder.mkdir()
    genes = [f"G{g:02d}" for g in range(30)]
    guides = [(f"{g}_{k}", g) for g in genes for k in range(3)] + [(f"ntg{k}", f"nontargeting_ntg{k}")
                                                                    for k in range(10)]
    loadings = rng.standard_normal((8, 40))
    for w in ("A1", "A2", "A3"):
        n = 3000
        pick = rng.integers(0, len(guides), n)
        x = rng.standard_normal((n, 8)) @ loadings + 0.2 * rng.standard_normal((n, 40))
        x[rng.random(n) < 0.01, 3] = np.inf
        x[rng.random(n) < 0.03, 5] = np.nan
        x[rng.random((n, 40)) < 0.002] = np.nan
        frame = pd.DataFrame(x, columns=[f"cell_ph_feat_{j}" for j in range(40)])
        frame.insert(0, "mitotic", rng.random(n) < 0.05)
        frame.insert(0, "gene", [guides[i][1] for i in pick])
        frame.insert(0, "sgRNA", [guides[i][0] for i in pick])
        frame.insert(0, "well", w)
        frame.to_parquet(folder / f"raw_{w}.parquet", row_group_size=700)
    return folder


@pytest.mark.parametrize("scope", ["well", "plate"])
def test_out_of_core_never_changes_the_profiles_of_a_clean_scope(tmp_path, scope):
    """For each ops_profile_clean_scope, out of core and in memory give md5-identical profiles."""
    cells = cell_tables(tmp_path / "cells")
    base = {"ops_profile_cells": str(cells), "plate": "P1", "ops_tvn_whiten_epsilon": 0.0,
            "ops_profile_recipe": RECIPE, "ops_profile_clean_scope": scope}
    genes_m, guides_m, info_m = ops_tvn.profile_cell_tables(dict(base))
    genes_o, guides_o, info_o = ops_tvn.profile_cell_tables(
        {**base, "ops_profile_out_of_core": True, "ops_profile_scratch_dir": str(tmp_path / "scratch")})
    assert info_m["mode"] == "in_memory" and info_o["mode"] == "out_of_core"
    assert info_m["clean_scope"] == info_o["clean_scope"] == scope
    assert info_m["loader"] == info_o["loader"] == ("streamed" if scope == "plate" else "per_well")
    assert content_md5(genes_m) == content_md5(genes_o) and content_md5(guides_m) == content_md5(guides_o)
    assert not os.listdir(tmp_path / "scratch")
    if scope == "well":   # the default: what the run gave before the setting existed
        genes_d, _, info_d = ops_tvn.profile_cell_tables({k: v for k, v in base.items()
                                                          if k != "ops_profile_clean_scope"})
        assert info_d["clean_scope"] == "well" and content_md5(genes_d) == content_md5(genes_m)
    else:                 # the same rows read whole and cleaned over the plate in memory
        from spacr.ops_engine import _ph_feature_columns

        values, metas, controls = [], [], set()
        for w in ("A1", "A2", "A3"):
            frame = pd.read_parquet(cells / f"raw_{w}.parquet")
            features = _ph_feature_columns(frame.columns)
            controls |= set(frame.sgRNA[frame.gene.str.startswith("nontargeting")])
            frame = frame[~frame.mitotic.to_numpy(bool)].reset_index(drop=True)
            x = frame[features].to_numpy(np.float32, copy=True)
            x[~np.isfinite(x)] = np.nan
            values.append(x)
            metas.append(ops_tvn._label_controls(pd.DataFrame({
                "plate": "P1", "well": w, "gene_symbol_0": frame.gene.astype(str).to_numpy(),
                "cell_barcode_0": frame.sgRNA.astype(str).to_numpy()}), "nontargeting"))
        genes_r, guides_r, _ = profiles(values, metas, sorted(controls))
        assert content_md5(genes_m) == content_md5(genes_r) and content_md5(guides_m) == content_md5(guides_r)


def test_plate_scope_refuses_a_step_that_needs_each_well(tmp_path):
    cells = cell_tables(tmp_path / "cells")
    with pytest.raises(ValueError, match="ops_profile_clean_scope"):
        ops_tvn.profile_cell_tables({"ops_profile_cells": str(cells), "plate": "P1", "ops_tvn_whiten_epsilon": 0.0,
                                     "ops_profile_recipe": {**RECIPE, "impute": "knn"},
                                     "ops_profile_clean_scope": "plate"})
    with pytest.raises(ValueError, match="ops_profile_clean_scope"):
        ops_tvn.clean_scope("column")


def keyed_reference(project, keys, row_filter=None, extra=()):
    """The in-RAM path of a key-frame subset: read each well whole, join the keys in their order."""
    values, metas = [], []
    for (plate, well), given in keys.items():
        frame = spacr_store.read_frame(
            project, table="cells",
            columns=["site", "label", "gene", "sgRNA", "nucleus_dapi_mean_intensity", "nucleus_area"] + FEATURES,
            where={"plate": plate, "well": well})
        frame = given.merge(frame.drop(columns=[c for c in given.columns if c in frame and c not in ("site", "label")]),
                            on=["site", "label"], how="left", sort=False)
        if row_filter is not None:
            frame = frame[np.asarray(row_filter(frame.assign(plate=plate, well=well)), bool)].reset_index(drop=True)
        values.append(frame[FEATURES].to_numpy(np.float32, copy=True))
        meta = pd.DataFrame({"plate": plate, "well": well, "gene_symbol_0": frame["gene"].astype(str).to_numpy(),
                             "cell_barcode_0": frame["sgRNA"].astype(str).to_numpy()})
        for c in extra:
            meta[c] = frame[c].to_numpy()
        metas.append(ops_tvn._label_controls(meta, "nontargeting", "well"))
    return values, metas


def key_frames(project, seed=5):
    """Per well, 80 % of the cells' (site, label) in a shuffled order, with the gene/guide of a 'join'."""
    rng = np.random.default_rng(seed)
    keys = {}
    for plate, well in ops_tvn.store_well_parts(project, "cells"):
        frame = spacr_store.read_frame(project, table="cells", columns=["site", "label", "gene", "sgRNA"],
                                       where={"plate": plate, "well": well})
        pick = rng.permutation(len(frame))[: int(0.8 * len(frame))]
        given = frame.iloc[pick].reset_index(drop=True)
        given["join_score"] = rng.random(len(given))
        keys[(plate, well)] = given
    return keys


def test_a_key_frame_subset_comes_back_in_its_own_order(project, tmp_path):
    folder, controls = project
    keys = key_frames(folder)
    values, metas, record = ops_tvn.stream_store_wells(folder, FEATURES, str(tmp_path / "w"), keys=keys,
                                                       row_block=1500)
    ram, ram_metas = keyed_reference(folder, keys, extra=("join_score",))
    assert record["cells"] == [len(k) for k in keys.values()]
    for a, b, ma, mb, given in zip(ram, values, ram_metas, metas, keys.values()):
        assert a.tobytes() == np.asarray(b).tobytes()
        pd.testing.assert_frame_equal(ma, mb, check_dtype=False)
        assert (mb["join_score"].to_numpy() == given["join_score"].to_numpy()).all()
    genes_a, guides_a, _ = profiles(ram, ram_metas, controls)
    genes_b, guides_b, _ = profiles(values, metas, controls, scratch_dir=str(tmp_path / "s"))
    assert content_md5(genes_a) == content_md5(genes_b) and content_md5(guides_a) == content_md5(guides_b)
    # in memory (scratch_dir None) the same bytes
    mem, _, _ = ops_tvn.stream_store_wells(folder, FEATURES, None, keys=keys)
    assert all(not isinstance(m, np.memmap) and m.tobytes() == np.asarray(v).tobytes() for m, v in zip(mem, values))


def test_missing_and_repeated_keys_are_refused(project, tmp_path):
    folder, _ = project
    keys = key_frames(folder)
    (plate, well), given = next(iter(keys.items()))
    lost = pd.concat([given, pd.DataFrame({"site": [99, 98], "label": [1, 1], "gene": "G000", "sgRNA": "G000_0",
                                           "join_score": 0.0})], ignore_index=True)
    with pytest.raises(ValueError, match="2 of %d keys are not in the parts" % len(lost)):
        ops_tvn.stream_store_wells(folder, FEATURES, None, keys={(plate, well): lost})
    with pytest.raises(ValueError, match="repeats"):
        ops_tvn.stream_store_wells(folder, FEATURES, None, keys={(plate, well): pd.concat([given, given.iloc[:3]])})


def test_a_whole_well_filter_equals_the_in_ram_mitotic_calls(project, tmp_path):
    """mitotic_calls normalises by the well, so it is called once on the well's chosen cells."""
    from spacr.gene_measurement_compare import mitotic_calls

    folder, controls = project
    keys = key_frames(folder, seed=8)

    def interphase(frame):
        return ~mitotic_calls(frame, dna="nucleus_dapi_mean_intensity", area="nucleus_area",
                              dna_z=1.5).to_numpy(bool)

    values, metas, record = ops_tvn.stream_store_wells(
        folder, FEATURES, str(tmp_path / "w"), keys=keys, row_filter=interphase,
        filter_columns=["nucleus_dapi_mean_intensity", "nucleus_area"])
    ram, ram_metas = keyed_reference(folder, keys, row_filter=interphase, extra=("join_score",))
    dropped = sum(len(k) for k in keys.values()) - sum(record["cells"])
    assert dropped > 0
    for a, b, ma, mb in zip(ram, values, ram_metas, metas):
        assert a.tobytes() == np.asarray(b).tobytes()
        pd.testing.assert_frame_equal(ma, mb, check_dtype=False)
    genes_a, guides_a, _ = profiles(ram, ram_metas, controls)
    genes_b, guides_b, _ = profiles(values, metas, controls, scratch_dir=str(tmp_path / "s"))
    assert content_md5(genes_a) == content_md5(genes_b) and content_md5(guides_a) == content_md5(guides_b)


def test_feature_columns_are_the_first_wells_order_kept_in_every_well(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def part(path, columns):
        table = pa.table({name: pa.array(["x"] * 3 if kind == pa.string() else np.zeros(3), type=kind)
                          for name, kind in columns})
        pq.write_table(table, str(path))
        return str(path)

    f64, f32, i64, s = pa.float64(), pa.float32(), pa.int64(), pa.string()
    first = [("cell_b", f64), ("nucleus_a", f32), ("cell_label", f64), ("cell_count", i64),
             ("cytoplasm_z", f64), ("cell_centroid_y", f64), ("gene", s), ("nucleus_only_here", f64)]
    second = [("cytoplasm_z", f32), ("nucleus_a", f64), ("cell_b", f64), ("cell_count", f64)]
    third = [("nucleus_a", f64), ("cell_b", f64), ("cytoplasm_z", f64), ("extra", f64)]
    source = {("P", "A1"): [part(tmp_path / "a.parquet", first)],
              ("P", "A2"): [part(tmp_path / "b.parquet", second), part(tmp_path / "c.parquet", third)]}
    assert ops_tvn.store_feature_columns(source) == ["cell_b", "nucleus_a", "cytoplasm_z"]


_PEAK = textwrap.dedent('''
    import json, sys, numpy as np, pandas as pd
    from spacr import ops_tvn
    folder, out = sys.argv[1], sys.argv[2]
    def anon():
        with open("/proc/self/status") as h:
            return next(int(l.split()[1]) for l in h if l.startswith("RssAnon:")) * 1024
    features = ["f%03d" % j for j in range(400)]
    warm = ops_tvn.stream_store_wells({('P', 'W'): [folder]}, features, out + "_warm",
                                      row_filter=lambda f: np.arange(len(f)) < 10)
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
    keys = None
    if sys.argv[3] == "keys":
        import pyarrow.parquet as pq
        frame = pq.read_table(folder, columns=["site", "label"]).to_pandas()
        keys = {('P', 'W'): frame.iloc[::-1].reset_index(drop=True)}
    base = anon()
    top[0] = base
    values, metas, record = ops_tvn.stream_store_wells({('P', 'W'): [folder]}, features, out, keys=keys)
    stop.append(1)
    t.join()
    print(json.dumps({"cells": int(sum(record["cells"])), "peak": top[0] - base}))
''')


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
@pytest.mark.parametrize("mode", ["rows", "keys"])
def test_memory_does_not_grow_with_the_well(tmp_path, mode):
    """Anonymous memory while streaming one well of 24,000 and one of 120,000 cells x 400 columns.

    The first call (a few rows) warms the imports and the Arrow memory pool, so the
    reading is what one well costs; the larger well is five times the smaller. ``keys``
    asks for every cell in reversed order, so every block is scattered.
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
            block = {"gene": np.full(4000, "G1"), "sgRNA": np.full(4000, "G1_1"),
                     "site": np.full(4000, a // 4000), "label": np.arange(4000)}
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
        done = subprocess.run([sys.executable, str(script), str(part), str(tmp_path / f"out{n}"), mode],
                              capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr[-3000:]
        import json

        peaks[n] = json.loads(done.stdout.strip().splitlines()[-1])["peak"]
    small, large = peaks[24000], peaks[120000]
    whole_well = 120000 * 400 * 4
    print(f"peak anonymous growth: 24k cells {small / 2**20:.1f} MB, 120k cells {large / 2**20:.1f} MB; "
          f"the 120k well is {whole_well / 2**20:.1f} MB")
    # what grows is the narrow columns of the well (keys: about 130 bytes a cell), not its features
    assert large - small < 0.15 * (whole_well - 24000 * 400 * 4)
    assert large < 0.4 * whole_well
