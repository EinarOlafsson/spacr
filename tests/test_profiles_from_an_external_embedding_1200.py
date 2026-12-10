"""Item 1200: gene and guide profiles from an external per-cell embedding, by the measured features' recipe.

A small synthetic plate (3 wells, gaps, infinities, a constant column, whole-number
columns, mitotic cells, non-targeting controls) is written twice: as a spaCR store
and as ``raw_<well>.parquet`` cell tables. ``profile_cell_tables`` with the
plate-wide clean, out of core, is the measured-feature profile. An "embedding"
that IS that feature matrix, keyed by plate, well, site and label (shuffled, with
the mitotic cells' rows too), must give the same profile through
``profile_from_embedding``. Fusion (S+E) is checked for its block scaling, its
shape and determinism; bad keys are refused; the read block is honoured.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from spacr import ops_embedding_profiles as oep
from spacr import ops_tvn
from spacr import store as spacr_store
from spacr.ops_engine import _ph_feature_columns

FEATURES = [f"cell_f{j:03d}" for j in range(36)]
WELLS = ("A1", "A2", "A3")


def content_md5(df: pd.DataFrame) -> str:
    """The content md5 of a profile table."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def make_frames(cells=(2200, 2400, 2600), seed=5):
    """One cell table per well: features with gaps, infinities, a constant and whole-number columns."""
    rng = np.random.default_rng(seed)
    genes = [f"G{g:03d}" for g in range(30)]
    guides = [(f"{g}_{k}", g) for g in genes for k in range(4)]
    guides += [(f"ntg{k:02d}", "nontargeting") for k in range(16)]
    loadings = rng.standard_normal((8, len(FEATURES)))
    effect = {g: rng.standard_normal(8) * 0.8 for g in genes}
    frames = {}
    for w, n in enumerate(cells):
        pick = rng.integers(0, len(guides), n)
        gene = np.array([guides[i][1] for i in pick])
        x = (rng.standard_normal((n, 8)) + np.stack([effect.get(g, np.zeros(8)) for g in gene])) @ loadings
        x += 0.3 * rng.standard_normal(x.shape) + 0.2 * w
        x[:, 3] = 1.5
        x[rng.random(n) < 0.08, 7] = np.nan
        x[rng.random(n) < 0.01, 9] = np.inf
        x[rng.random(x.shape) < 0.002] = np.nan
        frame = pd.DataFrame({"well": WELLS[w], "gene": gene, "sgRNA": [guides[i][0] for i in pick],
                              "mitotic": rng.random(n) < 0.08, "site": np.arange(n) % 5,
                              "label": np.arange(n) // 5 + 1})
        for j, name in enumerate(FEATURES):
            frame[name] = (np.nan_to_num(x[:, j] * 50, nan=0, posinf=0).astype(np.int64) if j % 9 == 4
                           else x[:, j])
        frames[WELLS[w]] = frame
    return frames


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """The same cells as a store project and as a folder of raw cell tables."""
    root = tmp_path_factory.mktemp("plate1200")
    frames = make_frames()
    project, raw = root / "store", root / "raw"
    raw.mkdir()
    for well, frame in frames.items():
        spacr_store.write_table(str(project), "cells", frame.drop(columns=["well"]), plate="P1", well=well,
                                sort_by=(), row_group_rows=700)
        frame.to_parquet(raw / f"raw_{well}.parquet", index=False)
    spacr_store.register(str(project))
    return {"store": str(project), "raw": str(raw), "frames": frames, "root": root}


def feature_embedding(frames, *, dtype=np.float32, seed=9, drop_mitotic=False):
    """The measured feature matrix as an embedding keyed by plate, well, site and label, rows shuffled."""
    keys, rows = [], []
    for well, frame in frames.items():
        chosen = frame[~frame["mitotic"]] if drop_mitotic else frame
        keys.append(pd.DataFrame({"plate": "P1", "well": well, "site": chosen["site"].to_numpy(),
                                  "label": chosen["label"].to_numpy()}))
        names = _ph_feature_columns(list(frame.columns))
        rows.append(np.stack([chosen[c].to_numpy().astype(np.float32) for c in names], axis=1))
    keys = pd.concat(keys, ignore_index=True)
    values = np.vstack(rows).astype(dtype)
    order = np.random.default_rng(seed).permutation(len(keys))
    return keys.iloc[order].reset_index(drop=True), values[order]


def write_parquet_source(path, keys, values):
    """An embedding Parquet file: the keys and one column per dimension."""
    frame = keys.copy()
    for j in range(values.shape[1]):
        frame[f"e_{j:03d}"] = values[:, j]
    frame.to_parquet(path, index=False, row_group_size=1500)
    return str(path)


def measured_profile(plate, tmp_path):
    """The measured-feature profile: profile_cell_tables, plate-wide clean, out of core."""
    return ops_tvn.profile_cell_tables({
        "ops_profile_cells": plate["raw"], "plate": "P1", "ops_profile_clean_scope": "plate",
        "ops_profile_out_of_core": True, "ops_profile_scratch_dir": str(tmp_path / "measured"),
        "ops_profile_recipe": "cell_tvn_nt"})


def test_an_embedding_that_is_the_feature_matrix_gives_the_measured_profile(plate, tmp_path):
    genes_m, guides_m, info_m = measured_profile(plate, tmp_path)
    keys, values = feature_embedding(plate["frames"])
    source = write_parquet_source(tmp_path / "emb.parquet", keys, values)
    genes_e, guides_e, info_e = oep.profile_from_embedding(plate["store"], source, scratch_dir=str(tmp_path / "s"),
                                                           memory_gb=1.0)
    for a, b in ((genes_m, genes_e), (guides_m, guides_e)):
        assert list(a.columns) == list(b.columns) and a.shape == b.shape
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        assert content_md5(a) == content_md5(b)
    assert info_e["pcs"] == info_m["pcs"] and info_e["cells"] == info_m["cells"]
    assert info_e["clean"]["columns_kept"] == info_m["clean"]["columns_kept"]
    assert genes_e.gene.str.startswith("NTpseudo").sum() == 4
    record = info_e["embedding"]
    mitotic = sum(int(f["mitotic"].sum()) for f in plate["frames"].values())
    assert record["rows_not_profiled"] == mitotic and record["rows_used"] + mitotic == len(keys)
    assert record["kind"] == "parquet" and record["dims"] == len(FEATURES) and info_e["features"] == 0
    assert os.listdir(tmp_path / "s") == []

    np.save(tmp_path / "emb.npy", values)
    genes_n, guides_n, info_n = oep.profile_from_embedding(
        plate["store"], {"values": str(tmp_path / "emb.npy"), "keys": keys}, scratch_dir=str(tmp_path / "s2"))
    assert content_md5(genes_n) == content_md5(genes_m) and content_md5(guides_n) == content_md5(guides_m)
    assert info_n["embedding"]["kind"] == "npy" and info_n["peak_rss_gb"] > 0


def test_fusion_scales_each_block_to_the_same_total_variance(plate, tmp_path):
    keys, values = feature_embedding(plate["frames"], dtype=np.float16, drop_mitotic=True)
    rng = np.random.default_rng(1)
    embedding = np.hstack([values, rng.standard_normal((len(values), 20)).astype(np.float16)])
    source = (embedding, keys)
    runs = [oep.profile_from_embedding(plate["store"], source, fuse_with_features=True, memory_gb=0.5,
                                       scratch_dir=str(tmp_path / f"f{i}"), row_block=1000) for i in range(2)]
    (genes, guides, info), (genes2, guides2, _) = runs
    assert content_md5(genes) == content_md5(genes2) and content_md5(guides) == content_md5(guides2)
    measured = ops_tvn.store_feature_columns(plate["store"])
    blocks = info["column_blocks"]
    assert blocks["widths"] == [len(measured), embedding.shape[1]] and info["features"] == len(measured)
    kept = np.asarray(info["clean"]["columns_kept"])
    assert blocks["kept"] == [int((kept < len(measured)).sum()), int((kept >= len(measured)).sum())]
    assert np.allclose(blocks["weights"], 1 / np.sqrt(blocks["kept"]))
    assert blocks["kept"][1] == embedding.shape[1] - 2
    assert info["embedding"]["dtype"] == "float16" and info["embedding"]["rows_not_profiled"] == 0
    pcs = [c for c in genes.columns if c.startswith("PC_")]
    assert len(pcs) == info["pcs"] and list(genes.columns) == ["gene", "n_cells"] + pcs
    assert list(guides.columns) == ["guide", "gene", "n_cells"] + pcs
    alone, _, _ = oep.profile_from_embedding(plate["store"], source, scratch_dir=str(tmp_path / "a"))
    assert alone.gene.tolist() == genes.gene.tolist() and alone.n_cells.tolist() == genes.n_cells.tolist()


def test_block_scaling_makes_a_block_weigh_the_same_whatever_its_width():
    weights, record = ops_tvn.block_scaling_weights([4, 9], kept=[0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    assert record == {"widths": [4, 9], "kept": [3, 9], "weights": [1 / np.sqrt(3), 1 / 3]}
    assert np.allclose(weights, [1 / np.sqrt(3)] * 3 + [1 / 3] * 9)
    rng = np.random.default_rng(0)
    z = rng.standard_normal((5000, 3))
    for width in (3, 30):
        block = np.repeat(z, width // 3, axis=1)
        w, _ = ops_tvn.block_scaling_weights([width])
        scaled = (block - block.mean(0)) / block.std(0) * w
        assert np.isclose(scaled.var(0).sum(), 1.0)
    empty, record = ops_tvn.block_scaling_weights([2, 2], kept=[0, 1])
    assert record["weights"] == [1 / np.sqrt(2), 0.0] and len(empty) == 2
    with pytest.raises(ValueError, match="widths of 1 or more"):
        ops_tvn.block_scaling_weights([3, 0])
    with pytest.raises(ValueError, match="outside"):
        ops_tvn.block_scaling_weights([3], kept=[5])


def test_bad_keys_are_refused(plate, tmp_path):
    keys, values = feature_embedding(plate["frames"])
    store = plate["store"]
    interphase = plate["frames"]["A2"].query("~mitotic").iloc[0]
    lost = ~((keys.well == "A2") & (keys.site == interphase.site) & (keys.label == interphase.label))
    with pytest.raises(ValueError, match=r"no row for 1 of the cells to profile .*P1 A2"):
        oep.profile_from_embedding(store, (values[lost.to_numpy()], keys[lost].reset_index(drop=True)))
    twice = pd.concat([keys, keys.iloc[:3]], ignore_index=True)
    with pytest.raises(ValueError, match="names 3 cells more than once"):
        oep.profile_from_embedding(store, (np.vstack([values, values[:3]]), twice))
    with pytest.raises(ValueError, match=r"no column \['label'\]"):
        oep.profile_from_embedding(store, (values, keys.drop(columns=["label"])))
    with pytest.raises(ValueError, match="missing values"):
        oep.profile_from_embedding(store, (values, keys.assign(site=keys.site.where(keys.index > 0))))
    with pytest.raises(ValueError, match="row for row"):
        oep.profile_from_embedding(store, (values[:-1], keys))
    with pytest.raises(ValueError, match="one matrix"):
        oep.profile_from_embedding(store, (values[:, 0], keys))
    with pytest.raises(ValueError, match="Parquet path"):
        oep.profile_from_embedding(store, 42)
    source = write_parquet_source(tmp_path / "e.parquet", keys, values)
    with pytest.raises(ValueError, match="no embedding column"):
        oep.profile_from_embedding(store, source, embedding_columns=["nothing"])
    with pytest.raises(ValueError, match="cell_state"):
        oep.profile_from_embedding(store, source, cell_state="mitotic_classifier")
    with pytest.raises(ValueError, match="memory_gb"):
        oep.profile_from_embedding(store, source, memory_gb=0)
    with pytest.raises(ValueError, match="row_block"):
        oep.profile_from_embedding(store, source, row_block=0)
    with pytest.raises(ValueError, match="knn impute"):
        oep.profile_from_embedding(store, source, recipe="brieflow_aggregate")


def test_a_store_that_repeats_a_cell_is_refused(tmp_path):
    frame = make_frames(cells=(400,))["A1"].drop(columns=["well"])
    frame.loc[5, ["site", "label"]] = frame.loc[4, ["site", "label"]].to_numpy()
    frame["mitotic"] = False
    spacr_store.write_table(str(tmp_path / "st"), "cells", frame, plate="P1", well="A1", sort_by=())
    spacr_store.register(str(tmp_path / "st"))
    keys = pd.DataFrame({"plate": "P1", "well": "A1", "site": np.arange(400) % 5, "label": np.arange(400) // 5 + 1})
    with pytest.raises(ValueError, match="store repeats 1 cells of P1 A1"):
        oep.profile_from_embedding(str(tmp_path / "st"), (np.zeros((400, 3), np.float32), keys))


def test_the_read_block_is_honoured_and_does_not_change_the_profile(plate, tmp_path):
    keys, values = feature_embedding(plate["frames"])
    source = write_parquet_source(tmp_path / "e.parquet", keys, values)
    small = oep.profile_from_embedding(plate["store"], source, row_block=333, scratch_dir=str(tmp_path / "a"))
    large = oep.profile_from_embedding(plate["store"], source, scratch_dir=str(tmp_path / "b"))
    assert small[2]["embedding"]["largest_read_rows"] == 333 and small[2]["embedding"]["row_block"] == 333
    assert large[2]["embedding"]["largest_read_rows"] <= ops_tvn.STREAM_ROWS
    assert content_md5(small[0]) == content_md5(large[0]) and content_md5(small[1]) == content_md5(large[1])


def test_a_list_column_source_and_every_cell_state(plate, tmp_path):
    keys, values = feature_embedding(plate["frames"])
    frame = keys.copy()
    frame["embedding"] = list(values)
    frame.to_parquet(tmp_path / "list.parquet", index=False)
    opened = oep.open_embedding_source(str(tmp_path / "list.parquet"))
    assert opened["dims"] == values.shape[1] and opened["dtype"] == "float"
    read = np.vstack([b for _, b in opened["blocks"](1000)])
    assert np.array_equal(read, values, equal_nan=True)
    seen = []
    genes, _, info = oep.profile_from_embedding(plate["store"], str(tmp_path / "list.parquet"), cell_state="all",
                                                memory_gb=None, report=seen.append)
    assert info["cells"] == len(keys) and info["embedding"]["rows_not_profiled"] == 0
    assert any("A3" in line for line in seen) and info["cell_state"] == "all"


def test_the_column_stack_reads_slices_only():
    a, b = np.arange(12, dtype=np.float32).reshape(4, 3), np.ones((4, 2), np.float16)
    stack = oep._ColumnStack([a, b])
    assert stack.shape == (4, 5) and len(stack) == 4
    assert np.array_equal(stack[1:3], np.hstack([a[1:3], b[1:3]]))
    assert np.array_equal(stack[0:2, 2:4], np.hstack([a[0:2, 2:3], b[0:2, 0:1]]))
    assert stack[0:2, 5:5].shape == (2, 0)
    with pytest.raises(TypeError, match="slices"):
        stack[[0, 1]]
    with pytest.raises(ValueError, match="different numbers of cells"):
        oep._ColumnStack([a, b[:2]])


def test_the_store_loader_reads_labels_alone(plate):
    values, metas, record = ops_tvn.stream_store_wells(plate["store"], [], None, carry=("site", "label"),
                                                       row_filter=lambda f: ~f["mitotic"].to_numpy(bool),
                                                       filter_columns=["mitotic"])
    assert [v.shape[1] for v in values] == [0, 0, 0]
    frame = plate["frames"]["A1"].query("~mitotic")
    assert metas[0]["site"].tolist() == frame["site"].tolist()
    assert metas[0]["label"].tolist() == frame["label"].tolist()
    assert record["cells"][0] == len(frame)
