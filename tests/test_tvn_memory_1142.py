"""Item 1142: _profile_embedding keeps no full-matrix copy of any well."""
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from spacr import ops_tvn

N_WELLS, N_CELLS, N_FEATURES = 6, 40000, 100


def _old_profile_embedding(values, metas, recipe, well_statistics="two_pass"):
    """Reference copy of the implementation before item 1142."""
    from sklearn.decomposition import PCA

    sizes = [len(m) for m in metas]
    if recipe["pca"] == "brieflow":
        np.random.seed(0)
        pick = np.sort(np.random.choice(sum(sizes), size=min(100000, sum(sizes)), replace=False))
        offsets = np.cumsum([0] + sizes)
        sample, sample_meta = [], []
        for i, x in enumerate(values):
            k = pick[(pick >= offsets[i]) & (pick < offsets[i + 1])] - offsets[i]
            sample.append(x[k])
            sample_meta.append(metas[i].iloc[k].reset_index(drop=True))
        batches = pd.concat(sample_meta, ignore_index=True)["batch_values"].to_numpy()
        pca = PCA(n_components=0.99).fit(ops_tvn._centerscale_by_batch(
            np.vstack(sample).copy(), batches, method=well_statistics, block=65536))
        parts = [pca.transform(ops_tvn._centerscale_by_batch(
            x.copy(), m["batch_values"].to_numpy(), method=well_statistics, block=65536)).astype(np.float32)
                 for x, m in zip(values, metas)]
    else:
        rng = np.random.default_rng(0)
        take = [min(s, int(round(100000 * s / sum(sizes)))) for s in sizes]
        scaled = []
        for x in values:
            mu, sd = ops_tvn._column_mean_sd(x, zero_sd="exact")
            x -= mu.astype(x.dtype, copy=False)
            x /= sd.astype(x.dtype, copy=False)
            scaled.append(x.astype(np.float32, copy=False))
        pca = PCA(n_components=0.99, random_state=0).fit(
            np.vstack([z[rng.choice(len(z), k, replace=False)] for z, k in zip(scaled, take)]))
        parts = [pca.transform(z).astype(np.float32) for z in scaled]
        del scaled
    return np.vstack(parts), int(pca.n_components_)


def _wells(n_wells=N_WELLS, n_cells=N_CELLS, n_features=N_FEATURES):
    rng = np.random.default_rng(1142)
    mix = rng.normal(size=(30, n_features)).astype(np.float32)
    values, metas = [], []
    for w in range(n_wells):
        z = rng.normal(size=(n_cells, 30)).astype(np.float32)
        x = (z @ mix + 0.1 * rng.normal(size=(n_cells, n_features)).astype(np.float32)
             + np.float32(w)).astype(np.float32)
        values.append(x)
        metas.append(pd.DataFrame({"batch_values": [f"w{w}"] * n_cells}))
    return values, metas


@pytest.mark.parametrize("pca", ["brieflow", "c0"])
def test_new_matches_old_on_many_wells(pca):
    recipe = {"pca": pca}
    old, k_old = _old_profile_embedding(*(lambda v, m: (v, m, recipe))(*_wells(5, 1500, 120)))
    v, m = _wells(5, 1500, 120)
    new, k_new = ops_tvn._profile_embedding(v, m, recipe)
    assert k_new == k_old
    assert new.dtype == np.float32 and new.shape == old.shape
    np.testing.assert_allclose(new, old, rtol=1e-4, atol=1e-4)


def _small_fit_pca(monkeypatch):
    """Fit the PCA on 2,000 rows and restart the peak after it, so only the per-well stage is measured."""
    import sklearn.decomposition as dec

    real = dec.PCA

    class SmallFit(real):
        def fit(self, X, y=None):
            fitted = super().fit(X[:2000])
            tracemalloc.reset_peak()
            return fitted

    monkeypatch.setattr(dec, "PCA", SmallFit)


def _peak(func, recipe):
    values, metas = _wells()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    out, _ = func(values, metas, recipe)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return peak, out


def test_peak_memory_is_about_halved(monkeypatch):
    _small_fit_pca(monkeypatch)
    recipe = {"pca": "brieflow"}
    old_peak, old = _peak(_old_profile_embedding, recipe)
    new_peak, new = _peak(ops_tvn._profile_embedding, recipe)
    print(f"peak old {old_peak / 1e6:.1f} MB, new {new_peak / 1e6:.1f} MB")
    np.testing.assert_allclose(new, old, rtol=1e-4, atol=1e-4)
    assert new_peak < 0.7 * old_peak
