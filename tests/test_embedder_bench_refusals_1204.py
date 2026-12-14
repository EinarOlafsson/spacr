"""Item 1204: what the embedder bench refuses, and the input forms it accepts beside the usual one."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from spacr import embedder_bench as B
from spacr.embedder import EmbedderChoice

from tests.test_embedder_bench_1204 import GENES, PAIRS, S_COLUMNS, RandomEncoder, _build, toy  # noqa: F401


@pytest.mark.parametrize("field, value, message", [
    ("cells_per_gene", 0, "cells_per_gene"), ("control_share", 1.0, "control_share"),
    ("held_out", 1.5, "held-out share"), ("cell_state", "metaphase", "cell_state")])
def test_a_spec_with_an_impossible_value_is_refused(field, value, message):
    with pytest.raises(B.BenchError, match=message):
        B.SubsetSpec(**{field: value})


def test_a_spec_is_read_from_a_spec_a_mapping_or_nothing():
    spec = B.SubsetSpec(seed=4)
    assert B.SubsetSpec.from_mapping(spec) is spec
    assert B.SubsetSpec.from_mapping(None) == B.SubsetSpec.for_tier(0)
    with pytest.raises(B.BenchError, match="unknown subset_spec keys"):
        B.SubsetSpec.from_mapping({"cells": 3})
    with pytest.raises(B.BenchError, match="tier must be"):
        B.SubsetSpec.for_tier(9)


@pytest.mark.parametrize("spec, message", [
    ({"genes": ("G00", "ABSENT")}, "no eligible cell"), ({"genes": 41}, "41 genes asked for"),
    ({"genes": ("G00", "G01"), "held_out": ("G05",)}, "not among the subset"),
    ({"genes": 4, "held_out": 5}, "5 held-out genes asked for"),
    ({"object_type": "nucleus"}, "no committed nucleus crops"),
    ({"plates": ("P9",)}, "no store well matches")])
def test_a_subset_the_project_cannot_give_is_refused_and_leaves_no_cache(toy, tmp_path, spec, message):  # noqa: F811
    with pytest.raises(B.BenchError, match=message):
        _build(toy["source"], tmp_path / "cache", **spec)
    assert not list(tmp_path.iterdir())


def test_listed_genes_are_drawn_as_listed_and_the_profile_needs_controls(toy, tmp_path):  # noqa: F811
    listed = {"genes": ("G01", "G00", "G02"), "held_out": ("G02",), "cells_per_gene": None}
    with pytest.raises(ValueError, match="needs control cells"):
        _build(toy["source"], tmp_path / "none", control_share=0.0, **listed)
    assert not list(tmp_path.iterdir())
    cache = _build(toy["source"], tmp_path / "cache", **listed)
    assert set(cache.cells.gene[~cache.cells.is_control]) == {"G00", "G01", "G02"}
    assert set(cache.rows("held_out").gene) == {"G02"}
    assert {"G00", "G01"} <= set(cache.rows("train").gene) and "G02" not in set(cache.rows("train").gene)
    assert len(cache.rows()) == len(cache.cells)
    with pytest.raises(B.BenchError, match="split must be"):
        cache.rows("test")


def test_projects_features_and_references_that_are_missing_are_refused(toy, tmp_path):  # noqa: F811
    with pytest.raises(B.BenchError, match="at least one project"):
        B.build_eval_cache([], {"tier": 0}, tmp_path / "a", pairs={"CORUM": PAIRS}, features=S_COLUMNS)
    with pytest.raises(B.BenchError, match="no measured feature"):
        B.build_eval_cache([toy["source"]], {"tier": 0}, tmp_path / "b", pairs={"CORUM": PAIRS}, features=[])
    with pytest.raises(B.BenchError, match="give reference_dir"):
        B.build_eval_cache([toy["source"]], {"tier": 0, "genes": 4}, tmp_path / "c", features=S_COLUMNS,
                           memory_gb=1.0)


def test_an_existing_folder_is_reused_refused_or_replaced(toy, tmp_path):  # noqa: F811
    out = tmp_path / "cache"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(B.BenchError, match="is not empty"):
        _build(toy["source"], out, genes=4)
    assert (out / "notes.txt").is_file()
    (out / "notes.txt").unlink()
    first = _build(toy["source"], out, genes=4)
    assert _build(toy["source"], out, genes=4).cache_id == first.cache_id
    with pytest.raises(B.BenchError, match="holds cache"):
        _build(toy["source"], out, genes=5)
    replaced = B.build_eval_cache([toy["source"]], {"tier": 0, "genes": 5}, out, features=S_COLUMNS, memory_gb=1.0,
                                  pairs={"CORUM": PAIRS, "STRING>=0.7": PAIRS}, overwrite=True)
    assert replaced.cache_id != first.cache_id and replaced.cells.gene[~replaced.cells.is_control].nunique() == 5


def test_a_cache_of_another_version_or_without_its_sources_is_refused(toy):  # noqa: F811
    cache = toy["cache"]
    older = B.EvalCache(cache.path, {**cache.manifest, "version": B.CACHE_VERSION + 1})
    with pytest.raises(B.BenchError, match="build it again"):
        older.verify()
    gone = B.EvalCache(cache.path, json.loads(json.dumps(cache.manifest)))
    gone.manifest["sources"][0]["project"] += "_moved"
    gone.manifest["sources"][0]["store"] += "_moved"
    with pytest.raises(B.BenchError, match="stale"):
        gone.verify(files=False)


def test_embeddings_given_as_a_table_are_put_in_cache_order(toy, tmp_path):  # noqa: F811
    cache = toy["cache"]
    rows = cache.cells.cache_row.to_numpy()
    values = np.random.default_rng(1).standard_normal((len(rows), 3)).astype(np.float32)
    order = np.random.default_rng(2).permutation(len(rows))
    columns = pd.DataFrame(values, columns=["e0", "e1", "e2"])
    by_row = columns.assign(cache_row=rows).iloc[order]
    by_key = pd.concat([cache.keys().reset_index(drop=True), columns], axis=1).iloc[order]
    by_row.to_parquet(tmp_path / "e.parquet")
    for given in (by_row, by_key, tmp_path / "e.parquet"):
        np.testing.assert_array_equal(B._aligned(given, cache), values)
    with pytest.raises(B.BenchError, match="needs cache_row or"):
        B._aligned(columns, cache)
    with pytest.raises(B.BenchError, match="cached cells once"):
        B._aligned(by_row.iloc[1:], cache)
    with pytest.raises(B.BenchError, match="does not hold"):
        B._aligned(by_key.assign(well="H12"), cache)


def test_an_embedding_with_a_missing_value_is_refused(toy):  # noqa: F811
    cache = toy["cache"]
    values = np.zeros((len(cache.cells), 4), np.float32)
    values[3, 1] = np.nan
    with pytest.raises(B.BenchError, match="1 non-finite"):
        B.score(values, cache, encoder_id="broken", results=False, n_boot=5)


def test_the_encoder_record_names_what_ran():
    choice = EmbedderChoice("dinov3", channels=(0,))
    name, record = B._encoder_record(choice, None, None)
    assert name.startswith("dinov3:") and record["kind"] == "embedder" and "weights" in record
    assert record["choice"] == dataclasses.asdict(choice)
    assert B._encoder_record(None, choice, "mine")[0] == "mine"
    name, record = B._encoder_record(RandomEncoder(), choice, None)
    assert name == "tiny_random" and record["kind"] == "callable" and record["record"] is None
    with pytest.raises(B.BenchError, match="encoder must be"):
        B._encoder_record(3, None, None)


@pytest.mark.parametrize("genes, held, reason", [
    (["A", "A", "B"], [True, True, False], "fewer than two"), (["A", "A", "B"], [True] * 3, "one cell")])
def test_a_probe_without_enough_cells_says_why_it_was_skipped(genes, held, reason):
    cells = pd.DataFrame({"gene": genes, "sgRNA": [f"{g}_0" for g in genes], "held_out": held, "is_control": False})
    found = B._probe({"E": np.zeros((3, 2), np.float32)}, cells, folds=3, k=2, seed=0)
    assert reason in found["skipped"]


def test_names_are_read_from_a_file_or_a_list(tmp_path):
    (tmp_path / "genes.txt").write_text("G00\n\n G01 \n", encoding="utf-8")
    assert B._names(str(tmp_path / "genes.txt")) == ("G00", "G01") == B._names("G00, G01,")
    assert B._names(None) is None and GENES[0] == "G00"
    assert B._int_list("0,2") == (0, 2) and B._int_list(None) == ()
