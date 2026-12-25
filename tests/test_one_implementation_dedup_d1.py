"""D1: each merged duplicate gives the same answer through its one owner.

Every expected value below was recorded from the old copies before they
were merged (2026-12-16, branch ws-dedup), so a test failing here means a
caller's output changed, not just that two functions disagree.
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pytest

from spacr import stitch_core
from spacr.checkpoint import file_hash


def _ncc_inputs():
    rng = np.random.default_rng(0)
    a = rng.random((17, 23)).astype(np.float32)
    b = (a * 0.7 + rng.random((17, 23)) * 0.3).astype(np.float32)
    c = (rng.random((9, 9)) * 1000).astype(np.uint16)
    d = (rng.random((9, 9)) * 1000).astype(np.uint16)
    return (a, b), (c, d)


def test_align_scores_overlaps_with_the_stitch_core_correlation():
    from spacr import align

    (a, b), (c, d) = _ncc_inputs()
    assert align._ncc is stitch_core._ncc
    assert stitch_core._ncc(a, b) == pytest.approx(0.921556815710917, rel=1e-12)
    assert stitch_core._ncc(c, d) == pytest.approx(0.10995340773795989, rel=1e-12)


@pytest.fixture
def blob(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(bytes(range(256)) * 5000 + b"spaCR")
    return path


MD5 = "91e7f5fc49d5fadc87365eafa63dc742"
SHA256 = "e9bc4e7c6f9d7a0d9f1c9362680b7409c30718576fbf22d3f47210e8a91e40e9"


def test_file_hash_gives_the_strings_the_old_copies_gave(blob):
    assert file_hash(blob) == SHA256
    assert file_hash(str(blob), "md5") == MD5
    assert file_hash(blob, "md5", chunk=7) == MD5
    assert file_hash(blob, "sha256", 1 << 23) == hashlib.sha256(blob.read_bytes()).hexdigest()
    with pytest.raises(OSError):
        file_hash(blob.parent / "missing")


@pytest.mark.parametrize("module", ["ops_reference", "cpg_cropped", "ops_run_infra", "gene_classes"])
def test_file_md5_is_a_deprecated_alias_for_one_release(module, blob):
    import importlib

    mod = importlib.import_module("spacr." + module)
    with pytest.warns(DeprecationWarning, match="file_hash"):
        assert mod.file_md5(str(blob)) == MD5


def test_kept_wrappers_still_answer_as_before(blob, tmp_path):
    from spacr import embedder, model_zoo, store, utils

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert utils._file_md5(str(blob)) == MD5
        assert utils._file_sha256(str(blob)) == SHA256
        assert utils._file_sha256(str(tmp_path)) is None
        assert store._sha256(str(blob)) == SHA256
        assert embedder._file_sha256(str(blob)) == SHA256
        assert model_zoo.sha256_file(blob) == SHA256
        with pytest.raises(model_zoo.ModelUnreadable):
            model_zoo.sha256_file(tmp_path / "missing.pt")


def test_example_data_checks_a_file_against_its_manifest_digest(blob):
    from spacr import example_data

    entry = {"sha256": SHA256, "bytes": blob.stat().st_size}
    assert example_data.is_whole(str(blob), entry) is True
    assert example_data.is_whole(str(blob), dict(entry, sha256=MD5)) is False


def test_utils_union_find_uses_the_ops_objects_root():
    from spacr import ops_objects, utils

    assert utils._root is ops_objects._root
    assert not hasattr(utils, "_union_find_root")
    parent = [0, 0, 1, 2, 3]
    assert ops_objects._root(parent, 4) == 0
    assert parent == [0, 0, 0, 2, 2]
    parent = {i: i for i in range(6)}
    utils._union_find_merge(parent, 4, 1)
    utils._union_find_merge(parent, 1, 3)
    assert [ops_objects._root(parent, i) for i in range(6)] == [0, 1, 2, 1, 1, 5]
    label = np.array([[1, 2, 3], [4, 5, 0]])
    assert utils._apply_union_find(label, parent).tolist() == [[1, 2, 1], [1, 3, 0]]


def test_one_mask_random_cmap_keeps_its_colours_and_random_draws():
    from spacr import plot, utils

    assert not hasattr(plot, "_generate_mask_random_cmap")
    assert not hasattr(utils, "_generate_mask_random_cmap")
    mask = np.array([[0, 1, 1], [0, 2, 7]], dtype=np.int32)
    state = np.random.get_state()
    try:
        np.random.seed(19)
        expected = np.random.rand(4, 4)
        expected[:, 3] = 1
        expected[0, :] = [0, 0, 0, 1]
        np.random.seed(19)
        cmap = plot.generate_mask_random_cmap(mask)
    finally:
        np.random.set_state(state)
    np.testing.assert_array_equal(cmap.colors, expected)


def test_deep_spacr_traces_through_the_ml_flowview_hooks(monkeypatch):
    from spacr import deep_spacr, ml

    for name in ("_flowview_event", "_flowview_pipeline", "_flowview_advance", "_flowview_metric"):
        assert getattr(deep_spacr, name) is getattr(ml, name)
    assert not hasattr(deep_spacr, "_FLOWVIEW_TRUE_VALUES")
    monkeypatch.delenv("SPACR_FLOWVIEW", raising=False)
    monkeypatch.delitem(__import__("sys").modules, "spacr.flowview.trace", raising=False)
    assert deep_spacr._flowview_event("advance", "x") is False
    sentinel = object()
    assert deep_spacr._flowview_pipeline("cv")(lambda _settings: sentinel)({}) is sentinel


def test_align_reads_wells_through_convert():
    from spacr import align, convert

    assert align._well_ids is convert._well_ids
    assert convert._well_ids("B7") == ("r2", "c7")
    assert convert._well_ids("weird") == ("weird", "weird")


def test_cache_budget_sweep_has_one_implementation(monkeypatch):
    import sys
    import types

    from spacr import crops

    calls = []
    fake = types.SimpleNamespace(install_budget_sweep=lambda: calls.append(1))
    monkeypatch.setitem(sys.modules, "spacr.qt.resource_cleanup", fake)
    crops._ensure_cache_budget_sweep()
    assert calls == [1]
    monkeypatch.setitem(sys.modules, "spacr.qt.resource_cleanup", None)
    crops._ensure_cache_budget_sweep()
    assert calls == [1]


def test_restart_state_writes_json_through_the_workspace_converter(tmp_path):
    from pathlib import Path

    from spacr import restart_state, workspace

    assert restart_state._jsonable is workspace._jsonable
    value = {"p": Path("/a/b"), 1: {3, 1, 2}, "t": (1, None), "o": object}
    assert workspace._jsonable(value) == {
        "p": "/a/b", "1": [1, 2, 3], "t": [1, None], "o": str(object)}


def test_recipes_and_macros_read_the_version_one_way():
    from spacr import macro

    recipes = pytest.importorskip("spacr.qt.recipes")
    assert recipes.spacr_version is macro._version
    from spacr.version import get_version

    assert macro._version() == str(get_version())


@pytest.mark.parametrize("text,expected", [
    ('{"attributes": null}', {}),
    ('{"attributes": {"spacr": {"kind": "labels"}}}', {"kind": "labels"}),
    ('{"attributes": {"other": 1}}', {}),
    ('{"zarr_format": 3}', {}),
    ("not json", {}),
])
def test_both_store_attribute_readers_give_the_owner_answer(tmp_path, text, expected):
    from spacr import image_store, ops_field_store

    store = tmp_path / "plate.ome.zarr"
    store.mkdir()
    (store / "zarr.json").write_text(text, encoding="utf-8")
    assert image_store._store_spacr_attrs(store) == expected
    assert ops_field_store._root_attrs(str(store)) == expected
    assert image_store._store_spacr_attrs(tmp_path / "missing") == {}
    assert ops_field_store._root_attrs(str(tmp_path / "missing")) == {}


def test_layout_and_archive_md5_are_the_owner_digest(blob):
    from spacr import project_layout, report

    assert project_layout._md5(str(blob)) == MD5
    assert report._archive_md5(blob) == MD5


def test_layout_folders_keep_the_v1_folder_or_go_to_v2(tmp_path):
    from spacr import project_layout as pl

    assert pl.reports_dir(str(tmp_path)) == str(tmp_path / pl.V1_RESULTS)
    assert pl.merged_dir(str(tmp_path)) == str(tmp_path / pl.MERGED)
