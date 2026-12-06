"""Item 1159: the out-of-core cells_to_profiles path is bit-identical to the in-memory one.

Synthetic plate: 3 wells of ~12,000 cells x 200 features, columns with more
than 5 % NaN, constant columns, non-targeting controls; the recipe
{pca 'brieflow', tvn 'brieflow', agg 'gene_trim', nt 'pseudo'} the plate A
reanalysis uses. Identity means max abs diff 0 AND equal content md5
(hash_pandas_object), as in the paper's REFERENCE.md.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn

RECIPE = {"pca": "brieflow", "tvn": "brieflow", "agg": "gene_trim", "nt": "pseudo"}
#: The nightly commit item 1159 was built on: the in-memory path must give what it gave.
BASE = "411d61219d"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def content_md5(df: pd.DataFrame) -> str:
    """The content md5 of REFERENCE.md."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def assert_identical(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Same shape, columns, keys as strings, max abs diff 0 and content md5."""
    assert a.shape == b.shape and list(a.columns) == list(b.columns)
    for key in ("gene", "guide"):
        if key in a:
            assert (a[key].astype(str).to_numpy() == b[key].astype(str).to_numpy()).all()
    pcs = [c for c in a.columns if str(c).startswith("PC_")]
    assert float(np.abs(a[pcs].to_numpy(np.float64) - b[pcs].to_numpy(np.float64)).max()) == 0.0
    assert content_md5(a) == content_md5(b)


def plate(wells=3, cells=12000, features=200, seed=7, raw=True):
    """Per-well float32 features (with gaps and constant columns when ``raw``), metas, control guides."""
    rng = np.random.default_rng(seed)
    genes = [f"G{g:03d}" for g in range(120)]
    guides = [(f"{g}_{k}", g) for g in genes for k in range(4)]
    controls = [f"ntg{k:02d}" for k in range(24)]
    guides += [(c, f"nontargeting_{c}") for c in controls]
    loadings = rng.standard_normal((25, features)).astype(np.float32)
    effect = {g: rng.standard_normal(25).astype(np.float32) * 0.6 for g in genes}
    values, metas = [], []
    for w in range(wells):
        n = cells + 500 * w
        pick = rng.integers(0, len(guides), n)
        guide = np.array([guides[i][0] for i in pick])
        gene = np.array([guides[i][1] for i in pick])
        latent = rng.standard_normal((n, 25)).astype(np.float32)
        latent += np.stack([effect.get(g, np.zeros(25, np.float32)) for g in gene])
        x = latent @ loadings + 0.3 * rng.standard_normal((n, features)).astype(np.float32) + w * 0.2
        x = x.astype(np.float32)
        if raw:
            x[:, 5] = 3.25                                        # constant everywhere
            x[:, 6] = 1.0                                         # constant after the fill
            x[rng.random(n) < 0.02, 6] = np.nan
            for j in (10, 11, 12):                                # well above 5 % missing
                x[rng.random(n) < 0.08, j] = np.nan
            x[rng.random(n) < 0.03, 20] = np.nan                  # below 5 %: filled
            x[rng.random(n) < 0.01, 21] = np.inf
            x[rng.random((n, features)) < 0.002] = np.nan          # scattered gaps
        values.append(x)
        metas.append(pd.DataFrame({
            "plate": "A", "well": f"A{w + 1}", "gene_symbol_0": gene, "cell_barcode_0": guide,
            "batch_values": f"A_A{w + 1}"}))
    return values, metas, controls


def run(values, metas, controls, recipe=RECIPE, epsilon=0.0, **kw):
    return ops_tvn.cells_to_profiles(values, [m.copy() for m in metas], ops_tvn.profile_recipe(recipe),
                                     whiten_epsilon=epsilon, control_guides=controls, min_cells=10, **kw)


def to_memmaps(values, folder):
    paths = []
    for i, x in enumerate(values):
        path = os.path.join(folder, f"well_{i}.npy")
        np.save(path, x)
        paths.append(path)
    return [np.load(p, mmap_mode="r") for p in paths], paths


def md5_file(path):
    with open(path, "rb") as handle:
        return hashlib.md5(handle.read()).hexdigest()


def test_out_of_core_with_clean_is_bit_identical(tmp_path):
    values, metas, controls = plate()
    genes, guides, info = run([x.copy() for x in values], metas, controls, clean=True)
    assert info["mode"] == "in_memory"
    maps, paths = to_memmaps(values, str(tmp_path))
    before = [md5_file(p) for p in paths]
    scratch = tmp_path / "scratch"
    o_genes, o_guides, o_info = run(maps, metas, controls, clean=True, scratch_dir=str(scratch))
    assert o_info["mode"] == "out_of_core" and o_info["embedding_on_disk"]
    assert_identical(genes, o_genes)
    assert_identical(guides, o_guides)
    assert len(genes) > 100 and len(guides) > 400
    clean = o_info["clean"]
    same = lambda record: {k: v for k, v in record.items() if k != "memory_gb"}  # the budget follows free memory
    assert same(clean) == same(info["clean"])
    # the default rule is s13c's: NaN only is missing, and the column holding inf gets a NaN SD
    assert clean["rule"] == "s13c"
    assert clean["dropped_missing"] == 3 and clean["dropped_constant"] == 3
    assert 20 in clean["columns_kept"] and 21 not in clean["columns_kept"]
    assert [md5_file(p) for p in paths] == before, "the input files were written"
    assert list(scratch.iterdir()) == [], "the cleaned scratch wells were not removed"


def test_out_of_core_on_clean_memmaps_matches_arrays(tmp_path):
    values, metas, controls = plate(raw=False)
    genes, guides, _ = run([x.copy() for x in values], metas, controls)
    maps, _ = to_memmaps(values, str(tmp_path))
    o_genes, o_guides, info = run(maps, metas, controls)
    assert info["mode"] == "out_of_core" and "clean" not in info
    assert_identical(genes, o_genes)
    assert_identical(guides, o_guides)
    # out_of_core=True on in-memory arrays takes the same path and leaves them untouched
    copies = [x.copy() for x in values]
    f_genes, _, f_info = run(copies, metas, controls, out_of_core=True)
    assert f_info["mode"] == "out_of_core"
    assert_identical(genes, f_genes)


@pytest.mark.parametrize("recipe,epsilon", [
    ({"pca": "c0", "tvn": "spacr", "agg": "gene_trim", "nt": "pseudo"}, 0.0),
    ({**RECIPE}, 3.0),
    ({"pca": "brieflow", "tvn": "brieflow", "agg": "gene", "nt": "barcode"}, 0.0),
])
def test_other_recipes_are_identical_too(tmp_path, recipe, epsilon):
    values, metas, controls = plate(wells=2, cells=6000, features=80, raw=False)
    genes, guides, _ = run([x.copy() for x in values], metas, controls, recipe=recipe, epsilon=epsilon)
    maps, _ = to_memmaps(values, str(tmp_path))
    o_genes, o_guides, info = run(list(maps), metas, controls, recipe=recipe, epsilon=epsilon)
    assert not info["embedding_on_disk"]
    assert_identical(genes, o_genes)
    assert_identical(guides, o_guides)
    # with a scratch folder the embedding itself is a memory map there, deleted at the end
    scratch = tmp_path / "scratch"
    d_genes, d_guides, info = run(list(maps), metas, controls, recipe=recipe, epsilon=epsilon,
                                  scratch_dir=str(scratch), keep_cells=True)
    assert info["embedding_on_disk"] and list(scratch.iterdir()) == []
    assert not isinstance(info["kept_cells"][0], np.memmap)
    assert_identical(genes, d_genes)
    assert_identical(guides, d_guides)


def test_clean_reads_a_chunked_reader_and_writes_memmaps(tmp_path):
    values, _, _ = plate(wells=2, cells=3000, features=40)

    class Reader:
        """Only ``shape`` and 2-D slicing, as an h5py or zarr array."""

        def __init__(self, x):
            self.x, self.shape = x, x.shape

        def __getitem__(self, key):
            if isinstance(key, tuple):
                assert all(isinstance(k, slice) for k in key)
            else:
                assert isinstance(key, slice)
            return self.x[key]

    in_ram, record = ops_tvn.clean_cell_features(values, columns=[f"f{j}" for j in range(40)],
                                                 column_block=7, row_block=1000, rule="finite")
    on_disk, disk_record = ops_tvn.clean_cell_features([Reader(x) for x in values], out_dir=str(tmp_path),
                                                       rule="finite")
    assert all(isinstance(m, np.memmap) for m in on_disk)
    for a, b in zip(in_ram, on_disk):
        assert a.dtype == np.float32 and np.array_equal(a, b) and np.isfinite(a).all()
    assert record["columns_kept"] == disk_record["columns_kept"]
    assert record["column_names"] == [f"f{j}" for j in record["columns_kept"]]
    # the fill is the median of the column's finite values over every well
    stacked = np.vstack(values)
    j = record["columns_kept"].index(20)
    column = stacked[:, 20]
    gap = ~np.isfinite(np.vstack(values)[:, 20])
    assert gap.any()
    assert (np.vstack(in_ram)[gap, j] == np.median(column[np.isfinite(column)])).all()


def test_clean_rules_s13c_and_finite():
    """'s13c' is the reference script's clean, reproduced; 'finite' treats inf as missing."""
    values, _, _ = plate(wells=3, cells=4000, features=40)
    width = 40
    s13c, record = ops_tvn.clean_cell_features(values, column_block=16)  # s13c's CB is 64
    # the reference, written as s13c does it: NaN share over all rows, then per block nanmedian + float32 std
    stacked = np.vstack(values)
    screened = np.flatnonzero(np.isnan(stacked).sum(0) / len(stacked) < 0.05)
    keep, fills = [], []
    for s in range(0, len(screened), 16):
        cols = screened[s:s + 16]
        block = stacked[:, cols].copy()
        median = np.nanmedian(block, axis=0)
        gap = np.isnan(block)
        block[gap] = np.broadcast_to(median, block.shape)[gap]
        sd = np.zeros(len(cols), np.float32)
        with np.errstate(invalid="ignore"):
            B, j0, js = block, 0, cols
            sd[j0:j0 + len(js)] = [B[:, j].std() for j in range(B.shape[1])]   # s13c's own line
            ok = sd > 0
        keep += list(cols[ok])
        fills += list(median[ok])
    assert record["columns_kept"] == keep
    expected = stacked[:, keep].copy()
    gap = np.isnan(expected)
    expected[gap] = np.broadcast_to(np.array(fills, np.float32), expected.shape)[gap]
    assert np.array_equal(np.vstack(s13c), expected)
    finite, strict = ops_tvn.clean_cell_features(values, rule="finite")
    assert 21 in strict["columns_kept"] and 21 not in record["columns_kept"]
    assert np.isfinite(np.vstack(finite)).all()
    assert width == record["columns_in"]
    # neither the kept columns nor the values depend on the column block width
    for block in (1, 7, 64, 512, "auto"):
        out, rec = ops_tvn.clean_cell_features(values, column_block=block)
        assert rec["columns_kept"] == keep
        assert np.array_equal(np.vstack(out), expected)
        screened = rec["columns_in"] - rec["dropped_missing"]
        assert rec["column_passes"] == -(-screened // rec["column_block"])


def test_auto_column_width_respects_the_memory_budget():
    values, _, _ = plate(wells=3, cells=4000, features=40)
    cells = sum(len(v) for v in values)
    # 9 bytes per cell and column: a budget for exactly 5 columns
    budget = cells * 9 * 5 / 1024 ** 3
    width, used = ops_tvn.clean_column_width(cells, 40, budget)
    assert width == 5 and used == budget
    assert ops_tvn.clean_column_width(cells, 40, 1e-12)[0] == 1          # clamped below
    assert ops_tvn.clean_column_width(cells, 40, 1000.0)[0] == 40        # clamped above
    assert ops_tvn.clean_column_width(cells, 40)[0] >= 1                 # from the available memory
    out, record = ops_tvn.clean_cell_features(values, memory_gb=budget)
    screened = record["columns_in"] - record["dropped_missing"]
    assert record["column_block"] == 5 and record["memory_gb"] == budget
    assert record["column_passes"] == -(-screened // 5)
    reference, fixed = ops_tvn.clean_cell_features(values, column_block=64)
    assert fixed["memory_gb"] is None and fixed["column_passes"] == 1
    assert fixed["columns_kept"] == record["columns_kept"]
    assert all(np.array_equal(a, b) for a, b in zip(out, reference))
    with pytest.raises(ValueError):
        ops_tvn.clean_cell_features(values, column_block="wide")
    with pytest.raises(ValueError):
        ops_tvn.clean_cell_features(values, rule="other")


def test_readers_need_clean():
    values, metas, controls = plate(wells=1, cells=500, features=10, raw=False)

    class Reader:
        shape = values[0].shape

    with pytest.raises(TypeError):
        run([Reader()], metas, controls)


def test_tvn_block_mode_is_bit_identical():
    """Block mode gives the whole-matrix result to the last digits; the dtype is exact.

    A BLAS may pick a different kernel, and so a different summation order,
    for a different number of rows (the hosted runners' OpenBLAS does for
    the 1234-row blocks against the 3000-row batches; the workstation's is
    bit-identical). The error of a 30-term dot product is bounded by
    30 eps times the size of its terms, not of its result, so float32 rows
    near zero differ by a few float32 ulps of the embedding's scale: float32
    is held to atol 30 eps(float32) max|x| (about 1.7e-5; the runners
    measured 1.2e-6); float64 keeps rtol 1e-6, atol 1e-9.
    """
    rng = np.random.default_rng(3)
    x = rng.standard_normal((9000, 30)).astype(np.float32)
    control = rng.random(9000) < 0.3
    batches = np.repeat(["a", "b", "c"], 3000)
    for rotation in ("brieflow", "eigh"):
        for epsilon, dtype in ((0.0, np.float32), (3.0, np.float64)):
            whole = ops_tvn.tvn_on_controls(x.astype(dtype), control, batches, whiten_epsilon=epsilon,
                                            rotation=rotation)[0]
            blocked = ops_tvn.tvn_on_controls(x.astype(dtype), control, batches, whiten_epsilon=epsilon,
                                              rotation=rotation, block=1234)[0]
            assert whole.dtype == blocked.dtype
            atol = 30 * np.finfo(np.float32).eps * float(np.abs(whole).max()) if dtype is np.float32 else 1e-9
            np.testing.assert_allclose(whole, blocked, rtol=1e-6, atol=atol)
    with pytest.raises(ValueError):
        ops_tvn.tvn_on_controls(np.asfortranarray(x), control, batches, block=100)


def _pre_1159_module():
    """``spacr/ops_tvn.py`` as it was at :data:`BASE`, imported inside the spacr package."""
    try:
        source = subprocess.run(["git", "-C", REPO, "show", f"{BASE}:spacr/ops_tvn.py"], check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git history with {BASE} is not available")
    import spacr

    path = os.path.join(os.path.dirname(spacr.__file__), "_ops_tvn_pre_1159_reference.py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(source)
    try:
        spec = importlib.util.spec_from_file_location("spacr._ops_tvn_pre_1159_reference", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        os.remove(path)
    return module


def test_in_memory_path_is_unchanged_from_before_1159():
    old = _pre_1159_module()
    values, metas, controls = plate(raw=False)
    for recipe, epsilon in ((RECIPE, 0.0), (RECIPE, 3.0),
                            ({"pca": "c0", "tvn": "spacr", "agg": "gene", "nt": "barcode"}, 0.0)):
        args = dict(whiten_epsilon=epsilon, control_guides=controls, min_cells=10)
        a = old.cells_to_profiles([x.copy() for x in values], [m.copy() for m in metas],
                                  old.profile_recipe(recipe), **args)
        b = ops_tvn.cells_to_profiles([x.copy() for x in values], [m.copy() for m in metas],
                                      ops_tvn.profile_recipe(recipe), **args)
        assert b[2]["mode"] == "in_memory"
        assert_identical(a[0], b[0])
        assert_identical(a[1], b[1])


def test_out_of_core_peak_grows_far_slower_than_in_memory(tmp_path, monkeypatch):
    """The memory each extra cell costs, out of core against in memory.

    tracemalloc counts every numpy allocation and no memory-mapped page.
    The PCA sample and fits are cut to 2,000 rows (as in
    tests/test_tvn_memory_1142.py) so the fixed cost of the 100,000-cell
    fit does not hide the per-cell cost, and the out-of-core projection
    block to 4,096 rows; both well sizes are above the 16,384-row read
    block of the statistics, so every fixed buffer is the same at both
    sizes. The in-memory inputs are
    allocated inside the traced region, since that path needs them in
    memory. The slope is what extrapolates to a 2.2-million-cell plate.
    """
    import sklearn.decomposition as dec

    class SmallFit(dec.PCA):
        def fit(self, X, y=None):
            return super().fit(X[:2000])

    monkeypatch.setattr(dec, "PCA", SmallFit)
    monkeypatch.setattr(ops_tvn, "PROFILE_PCA_SAMPLE", 2000)
    monkeypatch.setattr(ops_tvn, "PROFILE_PROJECT_ROWS", 4096)

    def peak(make, metas, controls):
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        run(make(), metas, controls)
        top = tracemalloc.get_traced_memory()[1] - base
        tracemalloc.stop()
        return top

    peaks = {}
    for cells in (20000, 50000):
        values, metas, controls = plate(wells=3, cells=cells, features=300, raw=False)
        folder = tmp_path / str(cells)
        folder.mkdir()
        maps, _ = to_memmaps(values, str(folder))
        del values
        n = sum(len(m) for m in metas)
        peaks[cells] = (n, peak(lambda: [np.array(m) for m in maps], metas, controls),
                        peak(lambda: list(maps), metas, controls))
    (n1, ram1, ooc1), (n2, ram2, ooc2) = peaks[20000], peaks[50000]
    ram_slope, ooc_slope = (ram2 - ram1) / (n2 - n1), (ooc2 - ooc1) / (n2 - n1)
    print(f"bytes per cell: in memory {ram_slope:.0f}, out of core {ooc_slope:.0f} "
          f"(features {300 * 4}); peaks {peaks}")
    assert ooc_slope < 0.35 * ram_slope
    assert ooc_slope < 300 * 4, "the out-of-core path grew by a feature row per cell"
