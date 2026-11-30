"""Item 1085: embeddings, medoid crops and cluster arrays use the shared crop store and the store."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import crop_store
from spacr import embedding_profiles as ep
from spacr import ops_clusters as oc
from spacr import ops_image_umap as oiu


def _fields(tmp_path):
    merged = tmp_path / "src" / "merged"
    merged.mkdir(parents=True)
    key = "Wk%5F1"
    for n, (well, site) in enumerate([("B02", 1), ("C03", 1)]):
        rng = np.random.default_rng(n)
        a = np.zeros((64, 64, 6), np.float32)
        a[..., :4] = rng.integers(100, 1000, size=(64, 64, 4))
        a[10:20, 10:20, 4] = 1
        a[12:16, 12:16, 5] = 1
        a[30:40, 30:42, 4] = 2
        np.save(merged / f"{key}_{well}_{site}_1.npy", a)
    return merged


def _cells():
    rows = [{"plate": "Wk_1", "well": w, "site": 1, "Metadata_cell_id": c, "moa": "DMSO"}
            for w in ("B02", "C03") for c in (1, 2)]
    return pd.DataFrame(rows)


def _written(path):
    return sorted(p.suffix for p in path.rglob("*") if p.is_file() and p.suffix in
                  (".npy", ".h5", ".png", ".npz"))


def test_crops_and_embeddings_land_in_the_stores_with_identical_values(tmp_path):
    merged = _fields(tmp_path)
    info = ep.write_crop_shard(merged, ep.select_crop_cells(_cells(), cap_per_well=0),
                               tmp_path / "crops", plate="Wk_1", size=16)
    rows = ep.shard_rows(info["shard"], "Wk_1")
    pairs = crop_store.read_crops(info["shard"], rows)
    field = np.load(merged / "Wk%5F1_B02_1_1.npy")
    np.testing.assert_array_equal(pairs[0][0].transpose(1, 2, 0), field[6:22, 6:22, :3].astype(np.uint16))
    assert pairs[0][0].dtype == np.uint16 and (tmp_path / "crops" / "crop.ome.zarr").is_dir()

    settings = {"crop_channels": "0,1,2", "embedding_channel_scale": "none"}
    spec = ep.embedding_spec(settings)
    encoder = lambda b: np.stack([b.mean(axis=(1, 2, 3)), b.max(axis=(1, 2, 3))], axis=1)  # noqa: E731
    result = ep.embed_crop_shard(info["shard"], spec, tmp_path / "emb", encoder=encoder, plate="Wk_1")
    values, cells = ep.read_embedding(result["path"], "Wk_1")
    from spacr.embeddings import _embed_plate

    raw = []
    for well, (y, x) in (("B02", (10, 10)), ("B02", (30, 30)), ("C03", (10, 10)), ("C03", (30, 30))):
        f = np.load(merged / f"Wk%5F1_{well}_1_1.npy")
        cy, cx = (14.5, 14.5) if y == 10 else (34.5, 35.5)
        y0, x0 = int(round(cy)) - 8, int(round(cx)) - 8
        label = 1 if y == 10 else 2
        win = f[y0:y0 + 16, x0:x0 + 16, :3].astype(np.uint16).astype(np.float32)
        raw.append(win * (f[y0:y0 + 16, x0:x0 + 16, 4] == label)[..., None])
    expected = _embed_plate(np.stack(raw), spec, encoder=encoder, record={}).values.astype(np.float32)
    assert values.dtype == np.float32 and np.array_equal(values, expected)
    assert cells["crop_row"].tolist() == [0, 1, 2, 3] and cells["moa"].tolist() == ["DMSO"] * 4
    assert _written(tmp_path / "crops") == [] and _written(tmp_path / "emb") == []


def test_a_legacy_npy_folder_is_still_read(tmp_path):
    values = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.save(tmp_path / "P.npy", values)
    pd.DataFrame({"plate": "P", "well": "A1"}, index=range(3)).to_parquet(tmp_path / "P.cells.parquet")
    got, cells = ep.read_embedding(tmp_path)
    np.testing.assert_array_equal(got, values)
    assert len(cells) == 3
    with pytest.raises(FileNotFoundError):
        ep.read_embedding(tmp_path / "nothing")


def test_medoid_crops_go_to_the_crop_store_and_old_files_still_read(tmp_path):
    rng = np.random.default_rng(0)
    items = [("c1", rng.random((8, 8, 2)).astype(np.float32)), ("c2", rng.random((8, 8, 2)).astype(np.float32))]
    oiu.write_medoid_crops(str(tmp_path), 3, items)
    got = oiu.read_medoid_crops(str(tmp_path))["3"]
    assert [i for i, _ in got] == ["c1", "c2"]
    for (_, a), (_, b) in zip(items, got):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert _written(tmp_path) == []
    old = tmp_path / "old"
    (old / "crops").mkdir(parents=True)
    np.save(old / "crops" / "g1_cellA.npy", items[0][1])
    legacy = oiu.read_medoid_crops(str(old))
    assert legacy["1"][0][0] == "cellA" and np.array_equal(legacy["1"][0][1], items[0][1])


def test_cluster_arrays_are_store_tables_and_old_npz_still_reads(tmp_path):
    rng = np.random.default_rng(1)
    cooc = (rng.random((5, 5)) > 0.5) * rng.random((5, 5))
    cooc = cooc.astype(np.float32)
    genes = np.array(list("abcde"))
    oc.write_cluster_arrays(str(tmp_path), "consensus_cooc", "t", genes, {"cooc": cooc}, sparse=True,
                            extra={"targeting": np.array([1, 1, 0, 1, 1], bool)})
    labels = rng.integers(-1, 3, size=(4, 5))
    oc.write_cluster_arrays(str(tmp_path), "ops_consensus_partitions", "s1", genes, {"labels": labels})
    saved = oc.read_cluster_arrays(str(tmp_path), "consensus_cooc", "t")
    assert saved["cooc"].dtype == np.float32 and np.array_equal(saved["cooc"], cooc)
    assert saved["genes"].tolist() == list("abcde") and saved["targeting"].tolist() == [1, 1, 0, 1, 1]
    assert np.array_equal(oc.read_cluster_arrays(str(tmp_path), "ops_consensus_partitions", "s1")["labels"], labels)
    assert _written(tmp_path) == []
    legacy = tmp_path / "old.npz"
    np.savez_compressed(legacy, labels=labels, genes=genes)
    other = tmp_path / "empty"
    other.mkdir()
    assert np.array_equal(oc.read_cluster_arrays(str(other), "x", "y", legacy=str(legacy))["labels"], labels)


def _run(tmp_path, monkeypatch, **extra):
    import spacr.embeddings as embeddings

    merged = _fields(tmp_path)
    monkeypatch.setattr(embeddings, "_backbone_encoder", lambda spec: (
        lambda b: np.stack([b.mean(axis=(1, 2, 3)), b.max(axis=(1, 2, 3))], axis=1)))
    return ep.run_embedding_profiles({
        "embedding_src": str(merged.parent), "embedding_cells": _cells(), "crop_window": 16,
        "crop_cap_per_well": 4, **extra})


def test_row_995_records_h5_shards_and_a_994_file_runs_on_the_crop_store(tmp_path, monkeypatch, caplog):
    import logging

    from spacr import settings as S

    assert S.DEFAULT_CHANGES[995] == {"crop_store": "h5_shards"} and S.SETTINGS_SCHEMA_VERSION >= 995
    settings = {}
    with caplog.at_level(logging.WARNING):
        S._fold_older_defaults(settings, 994, known={"crop_store"})
    assert settings["crop_store"] == "h5_shards" and "spacr_crops" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        result = _run(tmp_path, monkeypatch, **settings)
    assert "HDF5" in caplog.text and result["shard"]["n_crops"] == 4
    assert (tmp_path / "src" / "embeddings" / "crops" / "crop.ome.zarr").is_dir()
    assert not list((tmp_path / "src" / "embeddings").rglob("*.h5"))
    current = {}
    S._fold_older_defaults(current, 995, known={"crop_store"})
    assert "crop_store" not in current


def test_an_explicit_h5_shards_works(tmp_path, monkeypatch, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        result = _run(tmp_path, monkeypatch, crop_store="h5_shards")
    assert "HDF5" in caplog.text and result["embedding"]["dims"] == 6
