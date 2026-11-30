"""Item 1102: a decode revote reads field caches, so it needs no sequencing tiles."""
import numpy as np
import pytest

from spacr import ops_engine
from spacr.validate import validate_settings


def _run(tmp_path, wells=("A1",)):
    for well in wells:
        folder = tmp_path / well / "decode_cache"
        folder.mkdir(parents=True)
        np.savez(folder / "site0001.npz", x=np.zeros(1))
        np.savez(folder / "site0002.npz", x=np.zeros(1))
    return tmp_path


def test_revote_needs_no_genotype_source(tmp_path):
    run = _run(tmp_path)
    settings = {"ops_decode_revote": True, "ops_phases": ["decode"],
                "genotype_source": str(tmp_path / "gone"), "dst_root": str(run)}
    assert ops_engine._tile_free_revote(settings, ["decode"])
    problems = validate_settings(settings, "ops")
    assert not [p for p in problems if p.setting in ("genotype_source", "src")
                and p.severity == "error"], problems
    index = ops_engine._revote_cache_index(str(run), ["a1"])
    assert sorted(index["A1"][1]) == [1, 2]


def test_revote_missing_cache_names_the_well(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(FileNotFoundError, match="well B2"):
        ops_engine._revote_cache_index(str(run), ["A1", "B2"])


def test_normal_decode_still_requires_genotype_source(tmp_path):
    settings = {"genotype_source": str(tmp_path / "gone"), "dst_root": str(tmp_path)}
    assert not ops_engine._tile_free_revote(settings, ["decode"])
    with pytest.raises(ValueError, match="genotype_source must be the folder"):
        ops_engine.run_ops(settings, phases=["decode"])
    problems = validate_settings({**settings, "ops_phases": ["decode"]}, "ops")
    assert any(p.setting == "genotype_source" for p in problems)


def test_revote_finds_store_caches_without_tiles(tmp_path):
    """Items 1102 + 1079: caches in decode_cache.zarr (no <well>/decode_cache folder)
    are found for named and unnamed wells, with their sites."""
    from spacr.ops_field_cache import save_field_arrays

    for site in (1, 3):
        save_field_arrays(str(tmp_path / "B2" / "decode_cache"), site, {"x": np.zeros(2)})
    assert not (tmp_path / "B2" / "decode_cache").is_dir() or not any(
        p.suffix == ".npz" for p in (tmp_path / "B2" / "decode_cache").iterdir())
    for wells in (["b2"], None):
        index = ops_engine._revote_cache_index(str(tmp_path), wells)
        assert sorted(index["B2"][1]) == [1, 3]
