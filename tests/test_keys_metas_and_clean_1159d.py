"""Item 1159d: a keys frame with s13c-style labels keeps every non-targeting cell, and the clean is unchanged.

Paper's s44c swap onto ``stream_store_wells`` lost 49,246 cells and all 63
NTpseudo genes: his keys frame already names a non-targeting cell's gene
``nontargeting_<sgRNA>`` (as s13c does), and the loader appended the guide
again (``nontargeting_<g>_<g>``), so the guide ``<g>_<g>`` fell in no pseudo
gene and every such cell became ``nontargeting_drop``. Here the labels are
built by hand exactly as s13c builds them and compared column by column, then
the profiles by content md5.

The clean became ~9x faster in 1159c (bounded reads into one preallocated
block); ``clean_cell_features`` at 0ad8e8f9c2 (before 1159c) must give the
same cleaned arrays and kept columns at every width and budget.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE = {"pca": "brieflow", "tvn": "brieflow", "agg": "gene_trim", "nt": "pseudo"}
FEATURES = [f"cell_f{j:03d}" for j in range(50)]
#: nightly before item 1159c's clean changes.
BEFORE_1159C = "0ad8e8f9c2"


def content_md5(df: pd.DataFrame) -> str:
    """The content md5 of REFERENCE.md."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def write_parts(folder, wells=("A1", "A2", "A3"), cells=4000, seed=21):
    """One Parquet part per well: raw gene 'nontargeting' for NT cells, site/label keys, gaps."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    genes = [f"G{g:03d}" for g in range(40)]
    guides = [(f"{g}_{k}", g) for g in genes for k in range(4)]
    guides += [(f"ntg{k:02d}", "nontargeting") for k in range(32)]
    loadings = rng.standard_normal((10, len(FEATURES)))
    effect = {g: rng.standard_normal(10) * 0.7 for g in genes}
    source = {}
    for w, well in enumerate(wells):
        n = cells + 300 * w
        pick = rng.integers(0, len(guides), n)
        gene = np.array([guides[i][1] for i in pick])
        x = (rng.standard_normal((n, 10)) + np.stack([effect.get(g, np.zeros(10)) for g in gene])) @ loadings
        x += 0.3 * rng.standard_normal(x.shape) + 0.1 * w
        x[:, 2] = 1.0
        x[rng.random(n) < 0.07, 6] = np.nan
        x[rng.random(x.shape) < 0.002] = np.nan
        table = {"site": np.arange(n) % 7, "label": np.arange(n) // 7 + 1, "gene": gene,
                 "sgRNA": np.array([guides[i][0] for i in pick])}
        table.update({name: x[:, j] for j, name in enumerate(FEATURES)})
        path = os.path.join(folder, f"{well}.parquet")
        pq.write_table(pa.table(table), path, row_group_size=900)
        source[("A", well)] = [path]
    return source


def s13c_keys(source, seed=4):
    """The keys frame of the genotype join, s13c-style: NT gene = 'nontargeting_' + sgRNA, shuffled, 85 %."""
    rng = np.random.default_rng(seed)
    keys = {}
    for key, (path,) in source.items():
        frame = pd.read_parquet(path, columns=["site", "label", "gene", "sgRNA"])
        frame = frame.iloc[rng.permutation(len(frame))[: int(0.85 * len(frame))]].reset_index(drop=True)
        nt = frame.gene.str.startswith("nontargeting")
        frame.loc[nt, "gene"] = "nontargeting_" + frame.loc[nt, "sgRNA"]
        keys[key] = frame
    return keys


def s13c_by_hand(source, keys):
    """Values and metas exactly as s13c builds them: gene_symbol_0, cell_barcode_0, batch_values = well."""
    values, metas = [], []
    for key, (path,) in source.items():
        frame = keys[key].merge(pd.read_parquet(path).drop(columns=["gene", "sgRNA"]), on=["site", "label"],
                                how="left", sort=False)
        values.append(frame[FEATURES].to_numpy(np.float32))
        metas.append(pd.DataFrame({"gene_symbol_0": frame.gene.to_numpy(), "cell_barcode_0": frame.sgRNA.to_numpy(),
                                   "batch_values": key[1]}))
    meta = pd.concat(metas, ignore_index=True)
    ntg = sorted(meta.cell_barcode_0[meta.gene_symbol_0.str.startswith("nontargeting")].unique())
    return values, metas, ntg


def run(values, metas, ntg, **kw):
    return ops_tvn.cells_to_profiles(values, [m.copy() for m in metas], ops_tvn.profile_recipe(RECIPE),
                                     whiten_epsilon=0.0, control_guides=ntg, min_cells=10, clean=True, **kw)


def test_s13c_style_keys_keep_every_nontargeting_cell(tmp_path):
    source = write_parts(str(tmp_path))
    keys = s13c_keys(source)
    hand, hand_metas, ntg = s13c_by_hand(source, keys)
    values, metas, record = ops_tvn.stream_store_wells(source, FEATURES, str(tmp_path / "w"), keys=keys)
    for a, b, ma, mb in zip(hand, values, hand_metas, metas):
        assert a.tobytes() == np.asarray(b).tobytes()
        for column in ("gene_symbol_0", "cell_barcode_0", "batch_values"):
            assert (ma[column].astype(str).to_numpy() == mb[column].astype(str).to_numpy()).all(), column
    genes_a, guides_a, info_a = run(hand, hand_metas, ntg)
    genes_b, guides_b, info_b = run(values, metas, ntg, scratch_dir=str(tmp_path / "s"))
    assert info_a["cells"] == info_b["cells"] == sum(len(k) for k in keys.values())   # nothing dropped
    pseudo = genes_a.gene.str.startswith("NTpseudo").sum()
    assert pseudo == len(ntg) // 4 and genes_b.gene.str.startswith("NTpseudo").sum() == pseudo
    assert content_md5(genes_a) == content_md5(genes_b) and content_md5(guides_a) == content_md5(guides_b)


def test_metas_from_keys_contract():
    frame = pd.DataFrame({"gene": ["G1", "nontargeting", "nontargeting_ntg02", "nontargeting_other"],
                          "sgRNA": ["G1_0", "ntg01", "ntg02", "ntg03"], "lane": [1, 1, 2, 2], "score": [.1, .2, .3, .4]})
    meta = ops_tvn.metas_from_keys(frame, "A", "A1", carry=["score"])
    assert meta.gene_symbol_0.tolist() == ["G1", "nontargeting_ntg01", "nontargeting_ntg02",
                                           "nontargeting_other_ntg03"]
    assert meta.cell_barcode_0.tolist() == ["G1_0", "ntg01", "ntg02", "ntg03"]
    assert set(meta.batch_values) == {"A1"} and meta.score.tolist() == [.1, .2, .3, .4]
    assert set(ops_tvn.metas_from_keys(frame, "A", "A1", batch_column="plate_well").batch_values) == {"A_A1"}
    assert ops_tvn.metas_from_keys(frame, "A", "A1", batch_column="lane").batch_values.tolist() == ["1", "1", "2", "2"]
    with pytest.raises(ValueError, match="batch_column"):
        ops_tvn.metas_from_keys(frame, "A", "A1", batch_column="nothing")


def test_batch_well_refuses_two_plates_with_one_well_name(tmp_path):
    source = write_parts(str(tmp_path), wells=("A1",), cells=500)
    both = {("P1", "A1"): source[("A", "A1")], ("P2", "A1"): source[("A", "A1")]}
    with pytest.raises(ValueError, match="plate_well"):
        ops_tvn.stream_store_wells(both, FEATURES, None)
    _, metas, _ = ops_tvn.stream_store_wells(both, FEATURES, None, batch_column="plate_well")
    assert [m.batch_values.iloc[0] for m in metas] == ["P1_A1", "P2_A1"]


def _module_at(commit):
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{commit}:spacr/ops_tvn.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {commit} is not available")
    import spacr

    name = f"_ops_tvn_at_{commit}"
    path = os.path.join(os.path.dirname(spacr.__file__), name + ".py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(source)
    try:
        spec = importlib.util.spec_from_file_location(f"spacr.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        os.remove(path)
    return module


@pytest.mark.parametrize("column_block, memory_gb", [(1, None), (7, None), (64, None), ("auto", 0.004),
                                                     ("auto", 0.02), ("auto", 20.0)])
def test_the_clean_does_the_same_work_as_before_1159c(tmp_path, column_block, memory_gb):
    """Same rows, same nanmedian rows, same kept columns, same cleaned arrays as the clean at 0ad8e8f9c2."""
    old = _module_at(BEFORE_1159C)
    source = write_parts(str(tmp_path))
    raw = [pd.read_parquet(p[0])[FEATURES].to_numpy(np.float32) for p in source.values()]
    raw[1][:, 3] = np.inf                                   # an infinite column: NaN SD, dropped
    maps = []
    for i, x in enumerate(raw):
        np.save(tmp_path / f"r{i}.npy", x)
        maps.append(np.load(tmp_path / f"r{i}.npy", mmap_mode="r"))
    for rule in ("s13c", "finite"):
        kw = dict(column_block=column_block, memory_gb=memory_gb, rule=rule, row_block=1000)
        a, ra = old.clean_cell_features([x.copy() for x in raw], **kw)
        b, rb = ops_tvn.clean_cell_features([x.copy() for x in raw], **kw)
        c, rc = ops_tvn.clean_cell_features(maps, out_dir=str(tmp_path / f"c_{rule}"), **kw)
        assert ra["columns_kept"] == rb["columns_kept"] == rc["columns_kept"]
        assert ra["cells"] == rb["cells"] == sum(len(x) for x in raw)
        assert (ra["column_block"], ra["column_passes"]) == (rb["column_block"], rb["column_passes"])
        assert ra["dropped_missing"] == rb["dropped_missing"] and ra["dropped_constant"] == rb["dropped_constant"]
        for x, y, z in zip(a, b, c):
            assert x.tobytes() == y.tobytes() == np.asarray(z).tobytes()
