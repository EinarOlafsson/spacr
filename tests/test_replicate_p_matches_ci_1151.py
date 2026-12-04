"""Item 1151: the paired-replicate test takes p from the same two-level draws as its interval.

Before 1151 ``p`` was the exact sign flip over the replicate means with the
genes fixed, while the interval resampled replicates and genes; with
gene-level variance a row could have p 0.004 and an interval spanning 0.
Now ``p = min(1, 2 min(P(D* <= 0), P(D* >= 0)) + 1/B)`` over the same draws,
so ``p < 0.05`` agrees with "the 95 % interval excludes 0". Item 1151b
resamples complexes as whole complexes (a cluster bootstrap), which makes
the complexes null calibrated. The two can only
differ when ``2 min(...)`` is within about ``2/B`` of 0.05 (the ``1/B`` term
and the percentile interpolation); such edge rows are skipped and counted.
"""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_clusters as oc

N_GENES = 60
REPLICATES = 8


def _reference(seed=0):
    """A small reference: random STRING pairs, complexes of 4 genes and every gene capped."""
    rng = np.random.default_rng(seed)
    pairs = np.array([(i, j) for i in range(N_GENES) for j in range(i + 1, N_GENES)])
    pairs = pairs[rng.choice(len(pairs), 300, replace=False)]
    members = [np.arange(k, k + 4) for k in range(0, N_GENES - 3, 4)]
    return {"n": N_GENES, "pi": pairs[:, 0], "pj": pairs[:, 1], "cx_members": members,
            "pgenes": np.arange(N_GENES)}


def _units(ref, shift, gene_sd, rep_sd, seed):
    """Two arms whose per-unit difference is ``shift`` + a fixed gene-level effect + replicate noise.

    The gene-level effect is drawn once per gene and is the same in every
    replicate, so the replicate means are tight while the genes vary.
    """
    rng = np.random.default_rng(seed)
    gene = rng.standard_normal(N_GENES) * gene_sd
    sizes = {"pr": len(ref["pi"]), "cx": len(ref["cx_members"]), "gm": N_GENES}
    unit_gene = {"pr": (gene[ref["pi"]] + gene[ref["pj"]]) / 2,
                 "cx": np.array([gene[m].mean() for m in ref["cx_members"]]), "gm": gene}
    a, b = {}, {}
    for kind, size in sizes.items():
        b[kind] = rng.standard_normal((REPLICATES, size)) * 0.01
        a[kind] = b[kind] + shift + unit_gene[kind] + rng.standard_normal((REPLICATES, size)) * rep_sd
    return a, b


def _excludes_zero(row):
    return row["ci_low"] > 0 or row["ci_high"] < 0


def test_p_below_005_iff_the_95_interval_excludes_0_with_gene_level_variance():
    ref = _reference()
    draws = 4000
    agree, edge, old_disagrees = 0, 0, 0
    for seed in range(12):
        for shift in (0.0, 0.01, 0.02, 0.04, 0.08):
            a, b = _units(ref, shift, gene_sd=0.1, rep_sd=0.005, seed=seed)
            for row in oc.paired_replicate_test(a, b, ref, seed=seed, draws=draws):
                if abs(row["p"] - 0.05) <= 3.0 / draws:
                    edge += 1
                    continue
                assert (row["p"] < 0.05) == _excludes_zero(row), row
                agree += 1
                old_disagrees += (row["p_signflip_genes_fixed"] < 0.05) != _excludes_zero(row)
    assert agree >= 150 and edge <= 10
    assert old_disagrees > 0


def test_the_secondary_signflip_column_is_the_genes_fixed_p_and_is_anti_conservative():
    ref = _reference()
    a, b = _units(ref, 0.01, gene_sd=0.1, rep_sd=0.005, seed=3)
    rows = oc.paired_replicate_test(a, b, ref, seed=0, draws=2000)
    for (kind, name), row in zip(oc.CALIBRATED_METRICS, rows):
        assert row["unit"] == name
        per_replicate = a[kind].mean(1) - b[kind].mean(1)
        assert row["p_signflip_genes_fixed"] == oc.signflip_exact(per_replicate)
        assert row["bootstrap_draws"] == 2000
    assert min(r["p_signflip_genes_fixed"] for r in rows) < 0.05
    assert any(r["p"] > 0.05 for r in rows if r["p_signflip_genes_fixed"] < 0.05)


def test_the_p_formula_on_known_draws():
    draws = np.array([-1.0] * 30 + [0.0] * 10 + [1.0] * 960)
    assert oc.two_level_p(draws) == pytest.approx(2 * 40 / 1000 + 1 / 1000)
    assert oc.two_level_p(draws, one_sided=True) == pytest.approx(40 / 1000 + 1 / 1000)
    assert oc.two_level_p(np.zeros(100)) == 1.0
    assert oc.two_level_p(np.ones(100)) == pytest.approx(0.01)


def _null_p(unit, n_sets=300):
    ref = _reference(1)
    ps = []
    for seed in range(n_sets):
        a, b = _units(ref, 0.0, gene_sd=0.05, rep_sd=0.02, seed=1000 + seed)
        ps += [r["p"] for r in oc.paired_replicate_test(a, b, ref, seed=seed, draws=1000) if r["unit"] == unit]
    return np.array(ps)


def _clopper_pearson(k, n):
    from scipy.stats import beta

    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


@pytest.mark.parametrize("unit", ["complexes", "STRING pairs", "STRING pairs, per-gene capped"])
def test_a_null_gives_roughly_uniform_p(unit):
    """Item 1151b: each endpoint against its own null.

    Complex recovery (cluster bootstrap over complexes) is calibrated: the
    Clopper-Pearson interval of the p < 0.05 rate holds 0.05 (before 1151b
    complexes were resampled through their genes and the rate was 27-33 %).
    The pair-based scores (gene bootstrap) are at or below 0.05.
    """
    ps = _null_p(unit)
    low, high = _clopper_pearson(int((ps < 0.05).sum()), len(ps))
    if unit == "complexes":
        assert low <= 0.05 <= high, (unit, (ps < 0.05).mean(), low, high)
    else:
        assert low <= 0.05, (unit, (ps < 0.05).mean(), low, high)
    assert 0.38 <= ps.mean() <= 0.62
    for q in (0.1, 0.25, 0.5, 0.75):
        assert abs((ps < q).mean() - q) <= 0.1


def test_resampling_complexes_through_their_genes_is_too_narrow_on_the_null():
    ref = _reference(1)
    hits = 0
    for seed in range(100):
        a, b = _units(ref, 0.0, gene_sd=0.05, rep_sd=0.02, seed=1000 + seed)
        draws = oc.two_level_draws(a["cx"] - b["cx"], "cx", ref, draws=1000, seed=seed, unit="gene")
        hits += oc.two_level_p(draws) < 0.05
    assert hits >= 15


def test_the_draw_units_and_their_defaults():
    ref = _reference()
    assert oc.DEFAULT_DRAW_UNITS == {"cx": "unit", "pr": "gene", "gm": "gene"}
    a, b = _units(ref, 0.01, gene_sd=0.1, rep_sd=0.005, seed=2)
    rows = oc.paired_replicate_test(a, b, ref, draws=500)
    assert [r["draw_unit"] for r in rows] == ["unit", "gene", "gene"]
    rows = oc.paired_replicate_test(a, b, ref, draws=500, draw_units={"cx": "gene"})
    assert rows[0]["draw_unit"] == "gene"
    default = oc.two_level_draws(a["cx"] - b["cx"], "cx", ref, draws=500, seed=4)
    assert np.array_equal(default, oc.two_level_draws(a["cx"] - b["cx"], "cx", ref, draws=500, seed=4, unit="unit"))
    with pytest.raises(ValueError, match="unit must be one of"):
        oc.two_level_draws(a["cx"] - b["cx"], "cx", ref, unit="pair")


def test_unit_components_join_units_that_share_genes():
    ref = {"n": 7, "pi": np.array([0, 1, 4]), "pj": np.array([1, 2, 5]),
           "cx_members": [np.array([0, 1, 2]), np.array([2, 3, 4]), np.array([5, 6, 6])], "pgenes": np.arange(7)}
    assert list(oc.unit_components("pr", ref)) == [0, 0, 1]
    assert list(oc.unit_components("cx", ref)) == [0, 0, 1]
    assert len(set(oc.unit_components("gm", ref))) == 7


def test_calibration_gate_and_holm_calls_use_the_two_level_p():
    ref = _reference()
    base, _ = _units(ref, 0.0, gene_sd=0.1, rep_sd=0.005, seed=7)
    copies = [_units(ref, 0.01, gene_sd=0.1, rep_sd=0.005, seed=20 + j)[0] for j in range(4)]
    table, share, passed = oc.calibration_gate(base, copies, ref, draws=1000)
    assert "p_signflip_genes_fixed" in table.columns
    assert share == table.groupby("unit").p.apply(lambda p: float((p < 0.05).mean())).to_dict()
    tests = table[table["copy"] == 0].reset_index(drop=True)
    called = oc.call_effects(tests)
    assert np.allclose(called["q"], oc._holm(tests["p"].to_numpy()))
    assert ((called["call"] != "no detectable effect") == (called["q"] < 0.05)).all()


def test_a_gate_record_written_before_1151_is_refused(tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    path = tmp_path / "calibration_gate.csv"
    pd.DataFrame({"unit": ["complexes"], "replicates": [20], "arm": ["consensus"], "jitter": [1.7e-3],
                  "p": [0.01], "diff_pts": [0.1], "copy": [0]}).to_csv(path, index=False)
    options = SimpleNamespace(replicates=20, gate_noise=1.7e-3)
    with pytest.raises(ValueError, match="1151"):
        oc._gate_record(str(path), options, "consensus")


# ------------------------------------------------------------------------------------------- item 1151b


def _reference_loop(d_rep_cx, B=10000, seed=0):
    """The master's reference complex-cluster bootstrap (item 1151b), verbatim as a loop."""
    d = np.atleast_2d(np.asarray(d_rep_cx, float))
    R, C = d.shape
    rng = np.random.default_rng(seed)
    stat = np.empty(B)
    for b in range(B):
        dU = d[rng.integers(0, R, R)].mean(0)
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
        stat[b] = (w * dU).sum() / max(w.sum(), 1e-12)
    p = min(1.0, 2 * min((stat <= 0).mean(), (stat >= 0).mean()) + 1.0 / B)
    return 100 * d.mean(), 100 * np.percentile(stat, 2.5), 100 * np.percentile(stat, 97.5), p, stat


@pytest.mark.parametrize("R,C,seed", [(20, 300, 0), (10, 15, 3), (5, 1, 7), (8, 64, 11)])
def test_the_complex_cluster_bootstrap_equals_the_reference_loop(R, C, seed):
    d = np.random.default_rng(R * C).standard_normal((R, C)) * 0.1 + 0.004
    effect, low, high, p, stat = _reference_loop(d, 2000, seed)
    assert np.array_equal(oc.cluster_bootstrap_draws(d, draws=2000, seed=seed, chunk_cells=5000), stat)
    assert oc.complex_cluster_bootstrap(d, B=2000, seed=seed) == (effect, low, high, p)


def test_the_paired_test_scores_complexes_with_the_complex_cluster_bootstrap():
    ref = _reference()
    a, b = _units(ref, 0.01, gene_sd=0.1, rep_sd=0.005, seed=5)
    row = oc.paired_replicate_test(a, b, ref, seed=9, draws=1500)[0]
    effect, low, high, p = oc.complex_cluster_bootstrap(a["cx"] - b["cx"], B=1500, seed=9)
    assert row["unit"] == "complexes" and row["draw_unit"] == "unit"
    assert (row["ci_low"], row["ci_high"], row["p"]) == (low, high, p)
    assert row["diff_pts"] == pytest.approx(effect, abs=1e-12)


def test_cluster_bootstrap_draws_checks_the_cluster_count():
    with pytest.raises(ValueError, match="clusters has"):
        oc.cluster_bootstrap_draws(np.zeros((3, 4)), [0, 1], draws=10)


def test_every_row_records_its_ci_method():
    ref = _reference()
    a, b = _units(ref, 0.0, gene_sd=0.05, rep_sd=0.02, seed=1)
    rows = oc.paired_replicate_test(a, b, ref, draws=200)
    assert [r["ci_method"] for r in rows] == ["cluster bootstrap (replicates x units)",
                                              "gene bootstrap (replicates x genes)",
                                              "gene bootstrap (replicates x genes)"]


def _synthetic_partitions(n_genes=240, k=40, seeds=20, moved=0.15):
    """Two arms of 20 seed partitions each on 60 disjoint 4-gene complexes."""
    rng = np.random.default_rng(42)
    members = [np.arange(c, c + 4) for c in range(0, n_genes, 4)]
    ref = {"n": n_genes, "cx_members": members, "pi": np.array([0]), "pj": np.array([1]),
           "pgenes": np.array([0, 1]), "pair_index": [np.array([0]), np.array([0])]}
    arms = {}
    for arm in ("a", "b"):
        base = rng.integers(0, k, n_genes)
        parts = []
        for _ in range(seeds):
            lab = base.copy()
            move = rng.random(n_genes) < moved
            lab[move] = rng.integers(0, k, move.sum())
            parts.append(lab)
        arms[arm] = np.vstack(parts)
    return ref, arms


def _recipe_rate(null, moved, n=150):
    ref, arms = _synthetic_partitions(moved=moved)
    nulls = {}
    units = lambda lab: oc.partition_units(lab, ref, nulls, 50)["cx"]
    base_a = np.vstack([units(lab) for lab in arms["a"]])
    hits = 0
    for i in range(n):
        if null == "1a":
            perm = np.random.default_rng(1151000 + i).permutation(ref["n"])
            d = (np.vstack([units(lab[perm]) for lab in arms["a"]])
                 - np.vstack([units(lab[perm]) for lab in arms["b"]]))
        else:
            split = np.random.default_rng(1152000 + i).permutation(20)
            d = base_a[split[:10]] - base_a[split[10:]]
        hits += oc.complex_cluster_bootstrap(d, B=2000, seed=i)[3] < 0.05
    return int(hits), n


def test_the_recipe_gene_label_permutation_null_is_calibrated_for_complexes():
    """Null recipe (1a): B 2,000, seed = null index, ``rng(1151000 + i)`` permutes the gene labels
    across every replicate partition of both arms.

    With seed partitions that agree (no replicate noise) the complexes
    p < 0.05 rate has a Clopper-Pearson interval holding 0.05 (9 / 150).
    """
    k, n = _recipe_rate("1a", moved=0.0)
    low, high = _clopper_pearson(k, n)
    assert low <= 0.05 <= high and k / n <= 0.1, (k / n, low, high)


@pytest.mark.parametrize("null", ["1a", "1b"])
def test_the_recipe_nulls_with_replicate_noise_are_not_anti_conservative(null):
    """Null recipe (1a) and (1b): ``rng(1152000 + i)`` splits arm A's 20 seeds 10 / 10.

    When 15 % of the genes move between seeds, resampling the replicates
    on top of the complexes counts the replicate noise twice and the test
    is conservative (1 / 150 and 0 / 150); it is never anti-conservative.
    """
    k, n = _recipe_rate(null, moved=0.15)
    assert _clopper_pearson(k, n)[0] <= 0.05 and k / n <= 0.05
