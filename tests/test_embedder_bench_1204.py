"""Item 1204 step 3: the embedder bench (spacr/embedder_bench.py), a fast cached evaluation.

A toy project holds committed cell crops (two wells, ragged boxes, three
channels) and a store whose ``cells`` table carries the measured features S:
40 genes in 10 complexes of 4, 4 guides each, plus 16 non-targeting guides;
S carries the complex identity of complexes 0-4 only. The answer is known:

- E = a linear transform of S adds nothing beyond S: S+E minus S is about 0
  and the ridge residual of E after S is about 0;
- E carrying complexes 5-9 (absent from S) adds information: S+E minus S is
  clearly above 0, its interval excludes 0, and most of E is not predicted by S.

No weights are downloaded: the crop path is run with a tiny random-weight
encoder.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from spacr import embedder as E
from spacr import embedder_bench as B
from spacr import store as spacr_store

WELLS = ("A1", "A2")
GENES = [f"G{g:02d}" for g in range(40)]
COMPLEXES = {f"C{c}": GENES[4 * c:4 * c + 4] for c in range(10)}
PAIRS = {(a, b) for members in COMPLEXES.values() for i, a in enumerate(members) for b in members[i + 1:]}
S_COLUMNS = [f"cell_f{j:02d}" for j in range(12)]
GRID, BOX, FIELDS = 10, 12, 14


def _code():
    """Each complex's latent code (fixed)."""
    rng = np.random.default_rng(11)
    return {c: rng.standard_normal(6) for c in COMPLEXES}


COMPLEX_OF = {g: c for c, members in COMPLEXES.items() for g in members}


def _latent(genes, half):
    """The latent code of each cell's gene, for complexes of ``half`` (0: C0-C4, 1: C5-C9), else 0."""
    code = _code()
    out = np.zeros((len(genes), 6))
    for i, g in enumerate(genes):
        c = COMPLEX_OF.get(g)
        if c is not None and (int(c[1:]) < 5) == (half == 0):
            out[i] = code[c]
    return out


def _project(root, seed=3):
    """Crops (two wells x 14 fields x 100 cells) and a store whose cells carry S."""
    from spacr.crop_store import CropPoolWriter, cut_crops

    rng = np.random.default_rng(seed)
    guides = [(f"{g}_{k}", g) for g in GENES for k in range(4)] + [(f"ntg{k:02d}", "nontargeting")
                                                                    for k in range(16)]
    load = rng.standard_normal((6, len(S_COLUMNS)))
    for well in WELLS:
        writer = CropPoolWriter(root, "P1", well, "cell", 3, crops_per_shard=64)
        frames = []
        for field in range(1, FIELDS + 1):
            image = rng.integers(100, 4000, (3, GRID * BOX, GRID * BOX)).astype(np.uint16)
            labels = np.zeros((GRID * BOX, GRID * BOX), np.int32)
            for k in range(GRID * GRID):
                y, x = (k // GRID) * BOX, (k % GRID) * BOX
                h, w = 4 + (k * 7) % 6, 4 + (k * 5) % 6
                labels[y + 2:y + 2 + h, x + 2:x + 2 + w] = k + 1
            writer.add(cut_crops(image, labels, margin=1), field=field)
            pick = rng.integers(0, len(guides), GRID * GRID)
            gene = np.array([guides[i][1] for i in pick])
            frame = pd.DataFrame({"gene": gene, "sgRNA": [guides[i][0] for i in pick], "mitotic": False,
                                  "site": field, "label": np.arange(1, GRID * GRID + 1)})
            frames.append(frame)
        writer.commit()
        cells = pd.concat(frames, ignore_index=True)
        measured = _latent(cells.gene, 0) @ load + 0.8 * rng.standard_normal((len(cells), len(S_COLUMNS)))
        for j, name in enumerate(S_COLUMNS):
            cells[name] = measured[:, j].astype(np.float32)
        spacr_store.write_table(str(root / "store"), "cells", cells, plate="P1", well=well, sort_by=())
    spacr_store.register(str(root / "store"))
    return {"project": str(root), "store": str(root / "store")}


def _build(source, out, **spec):
    """A tier 0 cache of the toy with given pairs."""
    return B.build_eval_cache([source], {"tier": 0, **spec}, out, pairs={"CORUM": PAIRS, "STRING>=0.7": PAIRS},
                              groups=COMPLEXES, features=S_COLUMNS, memory_gb=1.0)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The toy project and its tier 0 cache."""
    root = tmp_path_factory.mktemp("bench")
    source = _project(root / "project")
    started = time.monotonic()
    cache = _build(source, root / "cache0")
    return {"root": root, "source": source, "cache": cache, "build_seconds": time.monotonic() - started}


class RandomEncoder:
    """A tiny random-weight encoder: per-plane pooled statistics of a fixed random projection."""

    in_channels = None
    bench_id = "tiny_random"

    def __init__(self, seed=0, dims=8):
        """Fix the random weights."""
        self.weights = np.random.default_rng(seed).standard_normal((3, dims)).astype(np.float32)

    def __call__(self, stack):
        """``(n, h, w, c)`` -> ``(n, 2 * dims)``."""
        planes = stack[..., :1].repeat(3, axis=-1) if stack.shape[-1] == 1 else stack[..., :3]
        projected = np.maximum(planes @ self.weights, 0)
        return np.concatenate([projected.mean(axis=(1, 2)), projected.max(axis=(1, 2))], axis=1)


def _planted(cache, strength=1.5, seed=5):
    """E carrying complexes 5-9, which S lacks."""
    rng = np.random.default_rng(seed)
    signal = _latent(cache.cells.gene, 1) @ rng.standard_normal((6, 16))
    return (strength * signal + rng.standard_normal(signal.shape)).astype(np.float32)


def _linear_of_s(cache, seed=6):
    """E = a linear transform of S (the cleaned per-cell S the bench uses)."""
    s = cache.s_matrix()
    return (s @ np.random.default_rng(seed).standard_normal((s.shape[1], 16))).astype(np.float32)


def test_the_cache_is_deterministic_and_its_id_stable(toy, tmp_path):
    cache = toy["cache"]
    again = _build(toy["source"], tmp_path / "again")
    assert again.cache_id == cache.cache_id
    pd.testing.assert_frame_equal(again.cells, cache.cells)
    assert again.manifest["files"] == cache.manifest["files"]
    other = _build(toy["source"], tmp_path / "other", seed=1)
    assert other.cache_id != cache.cache_id
    assert not other.cells[list(B._KEYS)].equals(cache.cells[list(B._KEYS)])
    # the same folder and spec reopens the cache; another spec in it is refused
    assert _build(toy["source"], cache.path).cache_id == cache.cache_id
    with pytest.raises(B.BenchError, match="holds cache"):
        _build(toy["source"], cache.path, seed=2)


def test_the_cache_holds_the_subset_crops_s_and_references(toy):
    from spacr.crop_store import committed_rows, read_crops

    cache = toy["cache"]
    cells = cache.cells
    targeting = cells[~cells.is_control]
    assert set(targeting.gene) == set(GENES) and targeting.groupby("gene").size().max() == 40
    share = cells.is_control.mean()
    assert 0.08 < share < 0.12
    manifest = cache.manifest
    assert manifest["code_sha"] is None or len(manifest["code_sha"]) >= 40
    assert manifest["source_fingerprint"]["sha256"] and manifest["crops"]["dtype"] == "uint16"
    assert set(cells.columns) >= {"plate", "well", "site", "label", "object_key", "crop_key", "offset",
                                  "height", "width", "bbox_y0"}
    # the cached crop is the stored crop, pixel for pixel, mask included
    rows = {(r["well"], str(r["field"]), str(r["object_label"])): r for r in committed_rows(toy["source"]["project"])}
    for i in (0, len(cells) // 2, len(cells) - 1):
        stored = read_crops(toy["source"]["project"], [rows[(cells.well[i], cells.site[i], cells.label[i])]])[0]
        cached = cache.read_crops([{"cache_row": i}])[0]
        np.testing.assert_array_equal(cached[0], stored[0])
        np.testing.assert_array_equal(cached[1], stored[1].astype(bool))
        assert cached[0].dtype == np.uint16
    # S is aligned to the rows, and the S profile covers the genes
    store_cells = pd.concat([pd.read_parquet(p) for paths in
                             __import__("spacr.ops_tvn", fromlist=["x"]).store_well_parts(str(cache.store)).values()
                             for p in paths]).sort_values("cache_row")
    np.testing.assert_array_equal(store_cells[S_COLUMNS].to_numpy(np.float32), cache.s_matrix(clean=False))
    assert set(cache.s_profiles().gene) >= set(GENES)
    assert cache.pairs("CORUM") == frozenset(PAIRS) and len(cache.groups()) == 10


def test_held_out_genes_are_excluded_where_required(toy):
    cache = toy["cache"]
    held = set(cache.held_out_genes)
    assert len(held) == 10 and held <= set(GENES)
    assert not set(cache.rows("train").gene) & held
    assert set(cache.rows("held_out").gene) == held
    found = B.score(_planted(cache), cache, 0, results=False, n_boot=50)
    assert found["probe_genes"] == len(held)
    assert found["probe_cells"] == len(cache.rows("held_out"))
    detail = json.loads(found["detail"])
    assert detail["retrieval"]["corum_held_out"]["arms"]["S"]["genes"] <= len(held)
    listed = _build(toy["source"], toy["root"] / "listed", held_out=("G00", "G05"))
    assert listed.held_out_genes == ["G00", "G05"] and not set(listed.rows("train").gene) & {"G00", "G05"}
    with pytest.raises(B.BenchError, match="not among"):
        _build(toy["source"], toy["root"] / "bad", held_out=("NOPE",))


def test_a_linear_transform_of_s_adds_nothing_and_a_planted_signal_adds_information(toy):
    cache = toy["cache"]
    linear = B.score(_linear_of_s(cache), cache, 0, encoder_id="linear_of_S", results=False, n_boot=200)
    planted = B.score(_planted(cache), cache, 0, encoder_id="planted", results=False, n_boot=200)
    print("linear", {k: linear[k] for k in ("info_beyond_s", "corum_delta_SE_S_lo", "corum_delta_SE_S_hi",
                                             "ridge_residual_share", "corum_mAP_S", "corum_mAP_S+E")})
    print("planted", {k: planted[k] for k in ("info_beyond_s", "corum_delta_SE_S_lo", "ridge_residual_share",
                                               "corum_mAP_S", "corum_mAP_S+E", "corum_mAP_E_resid",
                                               "probe_linear_E", "probe_linear_S")})
    assert abs(linear["info_beyond_s"]) < 0.05
    assert linear["ridge_residual_share"] < 1e-3
    assert planted["info_beyond_s"] > 0.15 and planted["corum_delta_SE_S_lo"] > 0
    assert planted["ridge_residual_share"] > 0.5
    assert planted["corum_mAP_E_resid"] > linear["corum_mAP_E_resid"]
    assert planted["probe_linear_E"] > planted["probe_chance"]
    for row in (linear, planted):
        assert row["corum_recall_S"] is not None and 0 <= row["corum_recall_S+E"] <= 1


def test_a_score_is_reproducible_and_appended_with_its_ids(toy, tmp_path):
    cache = toy["cache"]
    results = tmp_path / "results.parquet"
    first = B.score(_planted(cache), cache, 0, encoder_id="planted", results=results, n_boot=50)
    second = B.score(_planted(cache), cache, 0, encoder_id="planted", results=results, n_boot=50)
    timing = {"embed_seconds", "score_seconds", "total_seconds", "scored_at", "detail"}
    assert {k: v for k, v in first.items() if k not in timing} == {k: v for k, v in second.items()
                                                                  if k not in timing}
    table = B.read_results(results)
    assert len(table) == 2 and set(table.cache_id) == {cache.cache_id} and set(table.tier) == {0}
    assert table.config_hash.nunique() == 1 and table.encoder_id.tolist() == ["planted", "planted"]
    with pytest.raises(B.BenchError, match="tier 0 cache"):
        B.score(_planted(cache), cache, 1, results=False)
    keyed = cache.keys().assign(**{f"d{j}": v for j, v in enumerate(_planted(cache).T)}).iloc[::-1]
    third = B.score(keyed, cache, results=False, n_boot=50)
    assert third["corum_mAP_S+E"] == first["corum_mAP_S+E"]
    with pytest.raises(B.BenchError, match="cache row order"):
        B.score(np.zeros((3, 4)), cache, results=False)


def test_the_crop_path_and_baselines_go_through_the_same_call_and_tier0_is_fast(toy):
    cache = toy["cache"]
    seen = []

    class Recording(RandomEncoder):
        """The random encoder, recording each batch it is given."""

        def __call__(self, stack):
            """Record the batch shape, then encode."""
            seen.append(stack.shape)
            return super().__call__(stack)

    policy = E.InputPolicy("pad_square", size=48)
    started = time.monotonic()
    row = B.score(Recording(), cache, 0, input_policy=policy, chunk=500, results=False, n_boot=100)
    elapsed = time.monotonic() - started
    print("tier 0 toy:", {"cells": row["cells"], "embed_s": row["embed_seconds"], "total_s": row["total_seconds"],
                          "build_s": round(toy["build_seconds"], 2), "info_beyond_s": row["info_beyond_s"]})
    assert row["encoder_id"] == "tiny_random" and row["dims"] == 3 * 16
    assert sum(n for n, *_ in seen) >= len(cache.cells) and max(n for n, *_ in seen) <= 500
    assert {tuple(shape[1:3]) for shape in seen} == {(48, 48)}
    encoder_record = json.loads(row["detail"])["encoder"]
    assert encoder_record["input_policy"] == policy.to_dict()
    assert encoder_record["input_policy_hash"] == policy.policy_hash
    resized = B.score(Recording(), cache, 0, input_policy=E.InputPolicy("resize_square", size=32),
                      chunk=500, results=False, n_boot=20)
    assert resized["config_hash"] != row["config_hash"]
    assert elapsed < 120 and toy["build_seconds"] < 120
    other = B.score(RandomEncoder(seed=1), cache, 0, results=False, n_boot=20)
    assert other["config_hash"] != row["config_hash"] or other["corum_mAP_E"] != row["corum_mAP_E"]
    s_row = B.score(B.BASELINE_S, cache, 0, results=False, n_boot=50)
    assert s_row["encoder_id"] == "S" and abs(s_row["info_beyond_s"]) < 0.05 and s_row["ridge_residual_share"] < 1e-3
    found = B.baseline_choices((0, 1, 2), spacrem_weights="/x/plate_a.pt", spacrem_sha256="a" * 64,
                               cell_dino_weights="/x/cd.pth", cell_dino_sha256="b" * 64,
                               cell_dino_variant="cell_dino_hpa_vitl16")
    assert set(found) == {"S", "dinov3", "spacrem_plate_a_pt", "cell_dino"}
    assert found["cell_dino"].weights == "/x/cd.pth" and found["spacrem_plate_a_pt"].weights_sha256 == "a" * 64
    assert set(B.baseline_choices((0,))) == {"S", "dinov3"}


def test_a_stale_or_altered_cache_is_refused(toy, tmp_path):
    import shutil

    source_root = tmp_path / "copy"
    shutil.copytree(toy["source"]["project"], source_root)
    source = {"project": str(source_root), "store": str(source_root / "store")}
    cache = _build(source, tmp_path / "cache")
    B.open_eval_cache(cache.path)
    part = next(p for paths in __import__("spacr.ops_tvn", fromlist=["x"]).store_well_parts(
        source["store"], "cells").values() for p in paths)
    stat = os.stat(part)
    os.utime(part, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    with pytest.raises(B.BenchError, match="stale"):
        B.open_eval_cache(cache.path)
    B.open_eval_cache(cache.path, check_sources=False)
    with open(cache.path / "s_cells.npy", "r+b") as handle:
        handle.seek(-4, os.SEEK_END)
        handle.write(b"\x00\x00\x80\x7f")
    with pytest.raises(B.BenchError, match="changed since"):
        B.open_eval_cache(cache.path, check_sources=False)
    with pytest.raises(B.BenchError, match="manifest"):
        B.open_eval_cache(tmp_path)


def test_successive_halving_keeps_the_best_share(toy):
    cache = toy["cache"]
    rounds = B.successive_halving({"planted": _planted(cache), "linear": _linear_of_s(cache)}, [cache],
                                  keep=0.5, results=False, n_boot=20)
    assert len(rounds) == 1 and rounds[0]["kept"] == ["planted"]
    with pytest.raises(B.BenchError, match="keep"):
        B.successive_halving({}, [cache], keep=0)


def test_the_command_line_builds_and_scores(toy, tmp_path, capsys):
    ref = tmp_path / "ref"
    ref.mkdir()
    pd.DataFrame([(g, c) for c, members in COMPLEXES.items() for g in members],
                 columns=["gene_name", "group"]).to_csv(ref / "corum_group_benchmark.tsv", sep="\t", index=False)
    pd.DataFrame([(a, b, 900) for a, b in sorted(PAIRS)],
                 columns=["a", "b", "combined_score"]).to_parquet(ref / "string_v12_ge400.parquet")
    project = toy["source"]["project"]
    out = tmp_path / "cache"
    code = B.main(["build-cache", "--project", f"{project}={toy['source']['store']}", "--out", str(out),
                   "--reference-dir", str(ref), "--held-out", "8", "--genes", "20"])
    assert code == 0
    built = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    cache = B.open_eval_cache(out)
    assert built["cache_id"] == cache.cache_id and len(cache.held_out_genes) == 8
    assert cache.manifest["references"]["CORUM"]["pairs_in_subset"] > 0
    np.save(tmp_path / "e.npy", np.random.default_rng(0).standard_normal((len(cache.cells), 8)).astype(np.float32))
    assert B.main(["score", "--cache", str(out), "--embeddings", str(tmp_path / "e.npy"),
                   "--encoder-id", "noise", "--n-boot", "20"]) == 0
    assert B.main(["score", "--cache", str(out), "--baseline", "S", "--n-boot", "20"]) == 0
    capsys.readouterr()
    assert B.main(["show", str(out / "results.parquet")]) == 0
    assert "noise" in capsys.readouterr().out
    assert B.main(["score", "--cache", str(tmp_path), "--baseline", "S"]) == 2
    from spacr.qt import run as spacr_run

    assert spacr_run(["embed-bench", "show", str(out / "results.parquet")]) == 0
    assert "noise" in capsys.readouterr().out
