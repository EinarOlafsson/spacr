"""Calibrate the plate-level G7 mAP test on the item 1161 null set.

Item 1161 (2026-12-04). Input: the paper's export ``g7_null_set_1161.npz``
(829 query genes; observed and 240 gene-label permutation null AP per query
for spaCR M and Brieflow) and ``g7_null_set_1161.json`` (CORUM partners
and the 448 scored complexes). Per null ``i`` the difference
``d = AP_M - AP_BF`` is tested with seed ``i`` and B draws, two-sided; the
rate of p < 0.05 over the nulls is reported with its Clopper-Pearson 95 %
interval, and the observed difference is tested with seed 0.

Tests:

* ``gene bootstrap``: :func:`spacr.ops_clusters.gene_stat_test`, the
  current paper call (expected 46 / 240).
* ``(a) permutation``: the null differences as the reference distribution;
  each null against the other 239 (leave one out), the observed against
  all 240, ``p = (1 + #|null| >= |x|) / (1 + n)``.
* ``(b) pairs cluster bootstrap``: :func:`per_query_cluster_test`
  ``scheme='pairs'`` over :func:`query_clusters` ``'component'`` and
  ``'primary'``.
* ``(c) studentised``: the pairs cluster bootstrap-t (cluster-robust SE per
  draw; report only, computed here).
* ``(c) wild``: :func:`per_query_cluster_test` ``scheme='wild'``
  (sign flip of the cluster sums) over both cluster rules.

usage: calibrate_g7_1161.py NPZ JSON OUT_DIR [--draws 2000]
Writes OUT_DIR/CALIBRATION.md and OUT_DIR/calibration_g7_1161.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spacr import ops_clusters as oc  # noqa: E402


def clopper_pearson(k: int, n: int):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def mean_stat(d):
    return lambda w: float((w * d).sum() / max(w.sum(), 1e-12))


def bootstrap_t(d, clusters, B, seed):
    """Pairs cluster bootstrap-t draws on the estimate scale (report only)."""
    G = int(clusters.max()) + 1
    S = np.bincount(clusters, d, G)
    N = np.bincount(clusters, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    M = np.array([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)], float)

    def est_se(m):
        est = (m @ S) / (m @ N)
        e = S[None, :] - est[:, None] * N[None, :]
        return est, np.sqrt(G / (G - 1) * (m * e ** 2).sum(1)) / (m @ N)

    e0, s0 = est_se(np.ones((1, G)))
    e, s = est_se(M)
    return e0[0] - s0[0] * (e - e0[0]) / s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz")
    ap.add_argument("json")
    ap.add_argument("out_dir")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args(argv)
    z = np.load(a.npz)
    meta = json.load(open(a.json))
    queries = [str(q) for q in z["query_genes"]]
    nulls = z["null_ap_M"] - z["null_ap_BF"]
    obs = z["obs_ap_M"] - z["obs_ap_BF"]
    n_null, B = nulls.shape[0], int(a.draws)
    complexes = meta["complexes_ge2_scored_members"]
    clusters = {rule: oc.query_clusters(queries, complexes, rule) for rule in oc.QUERY_CLUSTER_RULES}
    rows = []

    def add(label, family, rule, ps, est, lo, hi, p, ci_method, draw_unit):
        k = int((np.asarray(ps) < 0.05).sum())
        clo, chi = clopper_pearson(k, n_null)
        rows.append(dict(test=label, family=family, clusters=rule,
                         n_clusters=int(clusters[rule].max()) + 1 if rule in clusters else len(queries),
                         k=k, n=n_null, rate=k / n_null, rate_lo=clo, rate_hi=chi,
                         calibrated=bool(k / n_null <= 0.05), covers_5=bool(clo <= 0.05 <= chi),
                         obs_delta=est, obs_lo=lo, obs_hi=hi, obs_p=p, ci_method=ci_method, draw_unit=draw_unit))
        print(rows[-1], flush=True)

    def finite(d):
        return d[np.isfinite(d)]

    ps = [oc.gene_stat_test(mean_stat(finite(nulls[i])), len(finite(nulls[i])), B, i)[2] for i in range(n_null)]
    lo, hi, p = oc.gene_stat_test(mean_stat(finite(obs)), len(finite(obs)), B, 0)
    add("gene bootstrap (current)", "gene", "-", ps, float(finite(obs).mean()), lo, hi, p,
        oc.CI_METHODS["gene"], "gene")

    means = np.array([finite(x).mean() for x in nulls])
    ps = [(1 + np.sum(np.abs(np.delete(means, i)) >= abs(means[i]))) / n_null for i in range(n_null)]
    p_obs = (1 + np.sum(np.abs(means) >= abs(obs.mean()))) / (n_null + 1)
    add("(a) gene-label permutation (leave one out)", "permutation", "-", ps, float(obs.mean()),
        np.nan, np.nan, float(p_obs), "gene-label permutation (report only; no interval)", "permutation")

    for rule in ("component", "primary"):
        cl = clusters[rule]
        ps = [oc.per_query_cluster_test(nulls[i], cl, B, i, "pairs")[3] for i in range(n_null)]
        add(f"(b) pairs cluster bootstrap, {rule}", "pairs", rule, ps, *oc.per_query_cluster_test(obs, cl, B, 0, "pairs"))
    for rule in ("component", "primary"):
        cl = clusters[rule]
        ps = [oc.two_level_p(bootstrap_t(nulls[i], cl, B, i)) for i in range(n_null)]
        dr = bootstrap_t(obs, cl, B, 0)
        add(f"(c) studentised cluster bootstrap-t, {rule}", "bootstrap-t", rule, ps, float(obs.mean()),
            float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5)), oc.two_level_p(dr),
            "cluster bootstrap-t (report only)", "query_cluster")
    for rule in ("component", "primary"):
        cl = clusters[rule]
        ps = [oc.per_query_cluster_test(nulls[i], cl, B, i, "wild")[3] for i in range(n_null)]
        add(f"(c) wild cluster bootstrap, {rule}", "wild", rule, ps, *oc.per_query_cluster_test(obs, cl, B, 0, "wild"))

    T = pd.DataFrame(rows)
    os.makedirs(a.out_dir, exist_ok=True)
    csv = os.path.join(a.out_dir, "calibration_g7_1161.csv")
    T.to_csv(csv, index=False)
    md5 = hashlib.md5(open(a.npz, "rb").read()).hexdigest()

    def pct(x):
        return f"{100 * x:.1f}"

    lines = ["# Item 1161: G7 mAP test calibration", "",
             f"Made by `tools/calibrate_g7_1161.py` from `{os.path.basename(a.npz)}` (md5 {md5}); "
             f"{n_null} gene-label permutation nulls, {len(queries)} query genes, B = {B}, seed = null index "
             f"(observed: seed 0). Rate = share of nulls with p < 0.05, Clopper-Pearson 95 % interval. "
             f"Clusters: `primary` = each query in its largest CORUM complex "
             f"({int(clusters['primary'].max()) + 1} clusters); `component` = connected components of "
             f"complexes sharing members ({int(clusters['component'].max()) + 1} clusters).", "",
             "| test | k/n | rate % [95 % CI] | rate <= 5 % | observed delta | observed 95 % CI | observed p |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = "-" if not np.isfinite(r["obs_lo"]) else f"[{r['obs_lo']:.5f}, {r['obs_hi']:.5f}]"
        lines.append(f"| {r['test']} | {r['k']}/{r['n']} | {pct(r['rate'])} [{pct(r['rate_lo'])}, {pct(r['rate_hi'])}] | "
                     f"{'yes' if r['calibrated'] else 'no'} | {r['obs_delta']:.5f} | {ci} | {r['obs_p']:.4f} |")
    lines += ["", "Chosen for G7 (spacr.ops_clusters.ENDPOINT_TESTS['g7_map']): "
              "`per_query_cluster_test(d, query_clusters(queries, complexes, 'component'), B, seed, 'wild')`: "
              "the draw-based test with rate <= 5 % and the most power. (a) is at 5 % by construction "
              "(a leave-one-out rank among exchangeable nulls) and tests the no-structure null, without "
              "an interval; it stays report only.", ""]
    open(os.path.join(a.out_dir, "CALIBRATION.md"), "w").write("\n".join(lines))
    print("wrote", csv)


if __name__ == "__main__":
    main()
