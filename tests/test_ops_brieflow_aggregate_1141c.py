"""Item 1141c: the 'brieflow_aggregate' profile recipe equals Brieflow's aggregate recipe on the same cells.

The reference below is written from Brieflow 2e41c7f (``workflow/lib/aggregate/filter.py``,
``align.py``, ``aggregate.py``; ``workflow/scripts/aggregate/filter.py``, ``align.py``,
``aggregate.py``; ``workflow/scripts/cluster/clean_aggregate.py``) with the aconcagua
aggregate settings (``drop_cols_threshold`` 0.05, ``drop_rows_threshold`` 0.01, ``impute``
true, ``contamination`` 0.01, ``batch_cols`` plate and well, ``variance_or_ncomp`` 0.99,
``num_align_batches`` 1, ``agg_method`` median, no perturbation-score threshold, Interphase
``min_cell_cutoff`` 10). Its only change is the intensity column suffix: Brieflow's
``_<channel>_mean`` is spaCR's ``_<channel>_mean_intensity``.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from spacr import ops_tvn as T

CHANNELS = ("dapi", "gfp", "a594", "af750")
WELLS = ("A1", "A2", "B1")


def _features(n=120):
    """Compartment-prefixed feature names, four of them the channel mean intensities."""
    names = [f"cell_{ch}_mean_intensity" for ch in CHANNELS]
    return names + [f"{('nucleus', 'cell', 'cytoplasm')[k % 3]}_f{k:03d}" for k in range(n - len(names))]


def _write_cells(folder, seed=0):
    """Stored cell tables: genes with a shared low-rank shift, control guides, sparse gaps."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    names = _features()
    loadings = rng.standard_normal((6, len(names)))
    effect = {g: rng.standard_normal(6) * 1.5 for g in range(10)}
    for w in WELLS:
        rows = []
        for g in range(10):
            for k in range(3):
                rows += [(f"G{g}", f"g{g}_{k}", effect[g])] * int(rng.integers(5, 9))
        for k in range(8):
            rows += [("nontargeting", f"nt{k}", np.zeros(6))] * 30
        latent = np.array([r[2] for r in rows]) + rng.standard_normal((len(rows), 6))
        x = latent @ loadings + rng.standard_normal((len(rows), len(names))) * 0.7 + rng.standard_normal(len(names))
        frame = pd.DataFrame(x.astype(np.float32), columns=names)
        gap = rng.random(frame.shape) < 0.002
        frame = frame.mask(gap)
        frame.insert(0, "well", w)
        frame.insert(1, "sgRNA", [r[1] for r in rows])
        frame.insert(2, "gene", [r[0] for r in rows])
        frame.insert(3, "mitotic", False)
        frame.to_parquet(folder / f"raw_{w}.parquet", index=False)
    return folder


def _bf_missing_values_filter(metadata, features, drop_cols_threshold=0.05, drop_rows_threshold=0.01,
                              batch_size=1000, sample_size=10000):
    """Brieflow ``missing_values_filter`` with ``impute=True``."""
    if not features.columns[features.isna().any()].tolist():
        return metadata, features
    na = features.isna().mean()
    features = features.drop(columns=na[na >= drop_cols_threshold].index.tolist())
    keep = features.isna().sum(axis=1) / features.shape[1] < drop_rows_threshold
    features, metadata = features.loc[keep], metadata.loc[keep]
    remaining = features.columns[features.isna().any()].tolist()
    if remaining:
        has_na = features[remaining].isna().any(axis=1)
        na_idx, full_idx = features.index[has_na], features.index[~has_na]
        np.random.seed(42)
        for i in range(0, len(na_idx), batch_size):
            batch = na_idx[i:i + batch_size]
            sampled = np.random.choice(full_idx, size=min(sample_size, len(full_idx)), replace=False)
            imputed = KNNImputer(n_neighbors=5).fit_transform(
                features.loc[np.concatenate([batch, sampled]), remaining])
            features.loc[batch, remaining] = pd.DataFrame(imputed[np.arange(len(batch))], index=batch,
                                                          columns=remaining)
    return metadata, features


def _bf_intensity_filter(metadata, features, contamination=0.01):
    """Brieflow ``intensity_filter``."""
    cols = [c for c in features.columns if any(c.endswith(f"_{ch}_mean_intensity") for ch in CHANNELS)]
    mask = LocalOutlierFactor(contamination=contamination, n_jobs=1).fit_predict(features[cols])
    return metadata[mask == 1].reset_index(drop=True), features[mask == 1].reset_index(drop=True)


def _bf_centerscale_by_batch(features, metadata, batch_col):
    """Brieflow ``centerscale_by_batch``."""
    for batch in metadata[batch_col].unique():
        ind = (metadata[batch_col] == batch).to_numpy()
        features[ind, :] = StandardScaler(copy=False).fit_transform(features[ind, :])
    return features


def _bf_centerscale_on_controls(embeddings, metadata, pert_col, control_key, batch_col=None):
    """Brieflow ``centerscale_on_controls`` with ``method='standard'``."""
    ctrl = metadata[pert_col].astype(str).str.startswith(control_key)
    if batch_col is not None:
        for batch in metadata[batch_col].unique():
            in_batch = metadata[batch_col] == batch
            ref = in_batch & ctrl
            if ref.sum() == 0:
                continue
            embeddings[in_batch.to_numpy()] = StandardScaler(copy=False).fit(
                embeddings[ref.to_numpy()]).transform(embeddings[in_batch.to_numpy()])
        return embeddings
    return StandardScaler(copy=False).fit(embeddings[ctrl.to_numpy()]).transform(embeddings)


def _bf_tvn_on_controls(embeddings, metadata, pert_col, control_key, batch_col):
    """Brieflow ``tvn_on_controls``."""
    ctrl = metadata[pert_col].str.startswith(control_key).to_list()
    embeddings = _bf_centerscale_on_controls(embeddings, metadata, pert_col, control_key)
    embeddings = PCA().fit(embeddings[ctrl]).transform(embeddings)
    embeddings = _bf_centerscale_on_controls(embeddings, metadata, pert_col, control_key, batch_col)
    target = np.cov(embeddings[ctrl], rowvar=False, ddof=1) + 0.5 * np.eye(embeddings.shape[1])
    for batch in metadata[batch_col].unique():
        in_batch = (metadata[batch_col] == batch).to_numpy()
        ref = in_batch & np.array(ctrl)
        if ref.sum() < embeddings.shape[1]:
            continue
        source = linalg.fractional_matrix_power(
            np.cov(embeddings[ref], rowvar=False, ddof=1) + 0.5 * np.eye(embeddings.shape[1]), -0.5)
        if not np.all(np.isfinite(source)):
            continue
        embeddings[in_batch] = np.matmul(embeddings[in_batch], source)
        embeddings[in_batch] = np.matmul(embeddings[in_batch], linalg.fractional_matrix_power(target, 0.5))
    return embeddings


def _brieflow_reference(folder, plate="P1", min_cells=10, permute=True):
    """Brieflow's filter, align and median aggregate on the stored cell tables, as one function."""
    names = _features()
    filtered = []
    for w in WELLS:
        cells = pd.read_parquet(folder / f"raw_{w}.parquet")
        cells = cells[~cells.mitotic].reset_index(drop=True)
        metadata = pd.DataFrame({"plate": plate, "well": w, "gene_symbol_0": cells.gene.astype(str),
                                 "cell_barcode_0": cells.sgRNA.astype(str)})
        features = cells[names]
        metadata, features = _bf_missing_values_filter(metadata, features)
        metadata, features = _bf_intensity_filter(metadata.reset_index(drop=True),
                                                  features.reset_index(drop=True))
        filtered.append(pd.concat([metadata, features], axis=1))
    data = pd.concat(filtered, ignore_index=True)
    np.random.seed(0)
    total = len(data)
    sample = np.sort(np.random.choice(total, size=min(100000, total), replace=False))

    def prepare(frame):
        metadata = frame[["plate", "well", "gene_symbol_0", "cell_barcode_0"]].copy()
        metadata["batch_values"] = metadata.plate.astype(str) + "_" + metadata.well.astype(str)
        control = metadata.gene_symbol_0 == "nontargeting"
        metadata.loc[control, "gene_symbol_0"] = "nontargeting_" + metadata.loc[control, "cell_barcode_0"]
        return metadata.reset_index(drop=True), frame.drop(columns=list(frame.columns[:4])).to_numpy(copy=True)

    meta_s, x_s = prepare(data.iloc[sample])
    pca = PCA(n_components=0.99).fit(_bf_centerscale_by_batch(x_s, meta_s, "batch_values"))
    order = np.random.permutation(total)
    if not permute:
        order = np.arange(total)
    frame = data.iloc[order].dropna(axis=1)
    frame[frame.columns[4:]] = frame[frame.columns[4:]].astype("float32")
    metadata, features = prepare(frame)
    features = pca.transform(_bf_centerscale_by_batch(features, metadata, "batch_values"))
    features = _bf_tvn_on_controls(features, metadata, "gene_symbol_0", "nontargeting", "batch_values")
    rows = []
    for pert, group in metadata.groupby("gene_symbol_0"):
        rows.append({"gene": pert, "n_cells": len(group), **{
            f"PC_{j}": v for j, v in enumerate(np.median(features[group.index.values, :], axis=0))}})
    genes = pd.DataFrame(rows)
    return genes[genes.n_cells > min_cells].set_index("gene")


ROWS = {"ops_profile_impute": "knn", "ops_profile_outlier_filter": "lof_1pct",
        "ops_profile_pca_sample": "pooled_seed0", "ops_profile_nt_grouping": "per_barcode",
        "ops_profile_aggregation": "cell_to_gene", "ops_tvn_whiten_epsilon": 0.0, "ops_well_statistics": "legacy"}
#: The pre-1166 default rows, now the named recipe ``legacy_median`` (item 1166): tests that set every row
#: themselves pin that name, whose TVN axes (``tvn`` 'spacr') are the ones these tests were written with.
LEGACY = "legacy_median"
DEFAULT_ROWS = {"ops_profile_impute": "median", "ops_profile_outlier_filter": "off",
                "ops_profile_pca_sample": "per_well", "ops_profile_nt_grouping": "pooled",
                "ops_profile_aggregation": "guide_then_gene", "ops_tvn_whiten_epsilon": 3.0,
                "ops_well_statistics": "two_pass"}


def test_the_preset_sets_the_rows_and_the_defaults_are_unchanged():
    from spacr.ops_settings import OPS_DEFAULTS

    assert T.PROFILE_PRESETS["brieflow_aggregate"] == ROWS
    # item 1166: the pre-1166 default rows are the named recipe legacy_median; the default is cell_tvn_nt
    # item 1166b: legacy_median also runs the aggregate phase's TVN tables on the legacy engine
    assert T.PROFILE_PRESETS["legacy_median"] == {**DEFAULT_ROWS, "ops_tvn_engine": "legacy"}
    assert OPS_DEFAULTS["ops_profile_recipe"] == "cell_tvn_nt"
    assert {k: OPS_DEFAULTS[k] for k in DEFAULT_ROWS} == {**DEFAULT_ROWS, "ops_profile_pca_sample": "pooled_seed0",
                                                          "ops_profile_aggregation": "cell_to_gene_trim"}
    recipe = T.profile_recipe("brieflow_aggregate")
    assert recipe == {"lof": 1, "impute": "knn", "pca": "brieflow", "agg": "gene", "nt": "barcode", "tvn": "spacr"}
    assert T.profile_recipe(" Brieflow_Aggregate ") == recipe
    assert T.profile_recipe(LEGACY) == T.PROFILE_RECIPE
    assert T.resolve_profile_settings({**DEFAULT_ROWS, "ops_profile_recipe": LEGACY})[0] == T.PROFILE_RECIPE
    got, settings = T.resolve_profile_settings({"ops_profile_recipe": "brieflow_aggregate"})
    assert got == recipe and {k: settings[k] for k in ROWS} == ROWS
    kept = T.resolve_profile_settings({"ops_profile_recipe": "brieflow_aggregate",
                                       "ops_tvn_whiten_epsilon": 3.0})[1]
    assert kept["ops_tvn_whiten_epsilon"] == 3.0
    explicit = {"ops_profile_recipe": "brieflow_aggregate", "ops_profile_aggregation": "guide_then_gene",
                "_meta_explicit_keys": ["ops_profile_aggregation", "ops_profile_recipe"]}
    assert T.resolve_profile_settings(explicit)[0]["agg"] == "guide"
    assert T.resolve_profile_settings({"ops_profile_recipe": "brieflow_aggregate",
                                       "ops_profile_aggregation": "cell_to_gene_trim"})[0]["agg"] == "gene_trim"
    with pytest.raises(ValueError, match="not a named recipe"):
        T.profile_recipe("brieflow")
    with pytest.raises(ValueError, match="ops_profile_pca_sample must be one of"):
        T.resolve_profile_settings({"ops_profile_pca_sample": "pooled"})


def _frames(result):
    genes, guides, info = result
    return genes, guides, info["tvn_whiten_epsilon"], info["recipe"]


def test_the_preset_equals_its_rows_set_one_by_one(tmp_path):
    folder = _write_cells(tmp_path / "cells", seed=3)
    base = {"ops_profile_cells": str(folder), "plate": "P1", "ops_profile_min_cells": 10}
    a = _frames(T.profile_cell_tables({**base, "ops_profile_recipe": "brieflow_aggregate"}))
    b = _frames(T.profile_cell_tables({**base, **ROWS, "ops_profile_recipe": LEGACY}))
    assert a[0].equals(b[0]) and a[1].equals(b[1]) and a[2:] == b[2:]


@pytest.mark.parametrize("row", sorted(ROWS))
def test_each_row_toggles_alone(tmp_path, row):
    folder = _write_cells(tmp_path / "cells", seed=4)
    base = {"ops_profile_cells": str(folder), "plate": "P1", "ops_profile_min_cells": 10}
    left_out = {"ops_profile_recipe": "brieflow_aggregate", row: DEFAULT_ROWS[row],
                "_meta_explicit_keys": [row, "ops_profile_recipe"]}
    a = _frames(T.profile_cell_tables({**base, **left_out}))
    b = _frames(T.profile_cell_tables({**base, **ROWS, row: DEFAULT_ROWS[row], "ops_profile_recipe": LEGACY}))
    assert a[0].equals(b[0]) and a[1].equals(b[1]) and a[2:] == b[2:]
    full = _frames(T.profile_cell_tables({**base, **ROWS, "ops_profile_recipe": LEGACY}))
    differs = (a[2:] != full[2:] or a[0].shape != full[0].shape
               or not np.array_equal(a[0].filter(like="PC_").to_numpy(), full[0].filter(like="PC_").to_numpy()))
    assert differs


def test_brieflow_aggregate_equals_brieflows_code_on_the_same_cells(tmp_path):
    """Equal up to float32 rounding, measured against Brieflow's own: its align step shuffles the rows
    (``np.random.permutation``), and with no whitening epsilon a one-ulp change before TVN moves the
    single-precision profiles by about 1e-3, so the tolerance is the spread between Brieflow's code run with
    and without that shuffle. In the same row order the filtered cells agree exactly and the per-cell PCA to one ulp.
    Brieflow's code runs at the number of BLAS threads the recipe holds: its result changes with that number.
    """
    folder = _write_cells(tmp_path / "cells")
    settings = {"ops_profile_cells": str(folder), "plate": "P1",
                "ops_profile_min_cells": 10, "ops_profile_recipe": "brieflow_aggregate"}
    genes, _guides, info = T.profile_cell_tables(settings)
    assert info["tvn_whiten_epsilon"] == 0.0 and info["recipe"] == T.profile_recipe("brieflow_aggregate")
    with T._pinned_blas(True, info["blas_threads"]):
        want = _brieflow_reference(folder)
        unshuffled = _brieflow_reference(folder, permute=False)
    got = genes.set_index("gene")
    assert sorted(got.index) == sorted(want.index)
    assert any(g.startswith("nontargeting_nt") for g in got.index)
    pcs = [c for c in got.columns if c.startswith("PC_")]
    assert pcs == [c for c in want.columns if c.startswith("PC_")]
    assert got.n_cells.to_dict() == want.loc[got.index].n_cells.to_dict()
    a = got[pcs].to_numpy(np.float64)
    b = want.loc[got.index, pcs].to_numpy(np.float64)
    own = unshuffled.loc[got.index, pcs].to_numpy(np.float64)
    spread = np.abs(own - b).max()
    assert np.abs(a - b).max() <= 3 * spread + 1e-6
    assert np.abs(a - b).max() < 1e-3 * max(1.0, np.abs(b).max())


def test_the_default_recipe_differs_from_brieflows(tmp_path):
    folder = _write_cells(tmp_path / "cells", seed=1)
    base = {"ops_profile_cells": str(folder), "plate": "P1", "ops_tvn_whiten_epsilon": 3.0,
            "ops_profile_min_cells": 10}
    named, _, _ = T.profile_cell_tables({**base, "ops_profile_recipe": "brieflow_aggregate"})
    default, _, info = T.profile_cell_tables({**base, "ops_profile_recipe": LEGACY})
    assert info["tvn_whiten_epsilon"] == 3.0 and info["recipe"] == T.PROFILE_RECIPE
    assert set(named.gene) != set(default.gene)


def _profile_rows(seed=0, n_cx=10, size=6, guides=3, d=20, n_nt=4):
    """Guide and gene rows in planted complexes, with ``n_nt`` non-targeting guide rows."""
    rng = np.random.default_rng(seed)
    pcs = [f"PC_{j}" for j in range(d)]
    scale = 3 * np.exp(-np.arange(d) / 5.0) + 0.1
    centres = rng.standard_normal((n_cx, d)) * scale
    rows = []
    for c in range(n_cx):
        for m in range(size):
            g = f"G{c}_{m}"
            for k in range(guides):
                rows.append((f"{g}_g{k}", g, int(rng.integers(12, 30)),
                             *(centres[c] + rng.standard_normal(d) * scale)))
    for k in range(n_nt):
        rows.append((f"nt{k}", f"nontargeting_nt{k}", 40, *(rng.standard_normal(d) * scale * 0.8)))
    guide_t = pd.DataFrame(rows, columns=["guide", "gene", "n_cells", *pcs])
    grouped = guide_t.groupby("gene", sort=True)
    gene_t = grouped[pcs].median()
    gene_t.insert(0, "n_cells", grouped.n_cells.sum())
    return gene_t.reset_index(), guide_t, pcs


def _known_biology(names, n_cx=10, size=6):
    from spacr import ops_cluster_search as ocs
    from spacr.cluster_search import KnownBiology

    names = list(names)
    index = {n: i for i, n in enumerate(names)}
    pairs = np.array([(index[f"G{c}_{a}"], index[f"G{c}_{b}"]) for c in range(n_cx) for a in range(size)
                      for b in range(a + 1, size)])
    train = np.array([ocs._parity(n) for n in names])
    return KnownBiology({"CORUM": (pairs, np.ones(len(pairs), bool))}, {}, train=train, evaluate=~train)


def _guide_tvn_reference(x, reference, keep, eps):
    """TVN on the reference rows written out: scale on them (variance + eps), rotate onto their axes, scale again."""
    def scale(values, ref):
        mean, var = ref.mean(0), ref.var(0)
        return (values - mean) / np.sqrt(var + eps) if eps > 0 else (values - mean) / np.where(var > 0, np.sqrt(var), 1)
    y = scale(x, x[reference])
    y = PCA(n_components=keep).fit(y[reference]).transform(y)
    return scale(y, y[reference])


@pytest.mark.parametrize("agg", ["guide", "gene"])
def test_guide_level_tvn_equals_the_written_out_reference(agg):
    genes, guides, pcs = _profile_rows(n_nt=30)
    recipe = T.profile_recipe({"agg": agg})
    g2, u2, record = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting", {"whiten_epsilon": 3.0})
    assert record["mode"] == "fixed" and record["whiten_epsilon"] == 3.0 and record["components"] == 20
    reference = guides.gene.str.startswith("nontargeting").to_numpy()
    x = np.vstack([guides[pcs].to_numpy(float), genes[pcs].to_numpy(float)])
    ref = np.concatenate([reference, np.zeros(len(genes), bool)])
    want = _guide_tvn_reference(x, ref, 20, 3.0)
    out = [f"PC_{j}" for j in range(20)]
    got_guides = u2[out].to_numpy()
    sign = np.sign((got_guides * want[:len(guides)]).sum(0))
    assert np.allclose(got_guides, want[:len(guides)] * sign, atol=1e-8)
    if agg == "guide":
        want_genes = pd.DataFrame(want[:len(guides)] * sign, columns=out).groupby(guides.gene.to_numpy()).median()
        want_genes = want_genes.loc[g2.gene].to_numpy()
    else:
        want_genes = want[len(guides):] * sign
    assert np.allclose(g2[out].to_numpy(), want_genes, atol=1e-8)
    assert g2[["gene", "n_cells"]].equals(genes[["gene", "n_cells"]])
    assert u2[["guide", "gene", "n_cells"]].equals(guides[["guide", "gene", "n_cells"]])


def test_guide_level_tvn_auto_choice_with_few_nt_guides():
    genes, guides, pcs = _profile_rows(n_nt=4)
    recipe = T.profile_recipe()
    target = ~genes.gene.str.startswith("nontargeting").to_numpy()
    seen = []

    def known(names):
        seen.append(list(names))
        return _known_biology(names)
    g2, u2, record = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting",
                                        {"whiten_epsilon": None, "criterion": "known_pairs", "known_biology": known})
    assert seen == [genes.gene[target].tolist()]
    assert record["mode"] == "auto" and record["reason"] == "chosen by data" and record["control_guides"] == 4
    assert 1 <= record["components"] <= 3 and record["whiten_epsilon"] in (0.0, 0.3, 1.0, 3.0, 10.0)
    assert {r["components"] for r in record["grid"]} <= {1, 2, 3}
    assert record["controls"]["shuffled_genes_auroc"] < record["best"]["dev_auroc"]
    assert [c for c in g2.columns if c.startswith("PC_")] == [f"PC_{j}" for j in range(record["components"])]
    assert np.isfinite(g2.filter(like="PC_").to_numpy()).all()
    _, _, fallback = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting",
                                        {"whiten_epsilon": None, "criterion": "known_pairs"})
    assert fallback["whiten_epsilon"] == 3.0 and fallback["components"] == 3 and "no known biology" in fallback["reason"]
    one = guides[~guides.guide.isin(["nt1", "nt2", "nt3"])]
    g3, u3, skipped = T._guide_level_tvn(genes, one, pcs, recipe, "nontargeting", {"whiten_epsilon": 3.0})
    assert skipped["mode"] == "skipped" and g3 is genes and u3 is one


def test_guide_level_tvn_off_changes_nothing(tmp_path):
    folder = _write_cells(tmp_path / "cells", seed=2)
    base = {"ops_profile_cells": str(folder), "plate": "P1", "ops_tvn_whiten_epsilon": 3.0,
            "ops_profile_min_cells": 10}
    assert T.guide_tvn_options(base) is None and T.guide_tvn_options({**base, "ops_profile_guide_tvn": False}) is None
    a_genes, a_guides, a_info = T.profile_cell_tables(base)
    b_genes, b_guides, b_info = T.profile_cell_tables({**base, "ops_profile_guide_tvn": False,
                                                       "ops_profile_guide_tvn_whiten_epsilon": 1.0})
    assert a_genes.equals(b_genes) and a_guides.equals(b_guides) and "guide_tvn" not in b_info
    c_genes, c_guides, c_info = T.profile_cell_tables({**base, "ops_profile_guide_tvn": True,
                                                       "ops_profile_guide_tvn_whiten_epsilon": 3.0})
    assert c_info["guide_tvn"]["mode"] == "fixed" and c_info["guide_tvn"]["control_guides"] == 8
    assert c_genes.gene.tolist() == a_genes.gene.tolist()
    assert not np.allclose(c_genes.filter(like="PC_").to_numpy()[:, :3], a_genes.filter(like="PC_").to_numpy()[:, :3])
    with pytest.raises(ValueError, match="ops_profile_guide_tvn_whiten_epsilon"):
        T.guide_tvn_options({"ops_profile_guide_tvn": True, "ops_profile_guide_tvn_whiten_epsilon": "big"})
