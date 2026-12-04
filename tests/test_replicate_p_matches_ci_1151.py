"""Item 1151: the paired-replicate test takes p from the same two-level draws as its interval.

Before 1151 ``p`` was the exact sign flip over the replicate means with the
genes fixed, while the interval resampled replicates and genes; with
gene-level variance a row could have p 0.004 and an interval spanning 0.
Now ``p = min(1, 2 min(P(D* <= 0), P(D* >= 0)) + 1/B)`` over the same draws,
so ``p < 0.05`` agrees with "the 95 % interval excludes 0". The two can only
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


def _null_p(unit):
    ref = _reference(1)
    ps = []
    for seed in range(150):
        a, b = _units(ref, 0.0, gene_sd=0.05, rep_sd=0.02, seed=1000 + seed)
        ps += [r["p"] for r in oc.paired_replicate_test(a, b, ref, seed=seed, draws=1000) if r["unit"] == unit]
    return np.array(ps)


@pytest.mark.parametrize("unit", ["STRING pairs", "STRING pairs, per-gene capped"])
def test_a_null_gives_roughly_uniform_p(unit):
    ps = _null_p(unit)
    assert 0.38 <= ps.mean() <= 0.62
    assert (ps < 0.05).mean() <= 0.10
    for q in (0.1, 0.25, 0.5, 0.75):
        assert abs((ps < q).mean() - q) <= 0.12


@pytest.mark.xfail(strict=True, reason="the two-level interval weights a complex by the mean multiplicity of "
                                       "its members, so with disjoint complexes it is too narrow; p shares the "
                                       "interval's draws and inherits that (follow-up, not item 1151)")
def test_a_null_gives_roughly_uniform_p_for_disjoint_complexes():
    ps = _null_p("complexes")
    assert (ps < 0.05).mean() <= 0.10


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
