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

usage: calibrate_g7_1161.py NPZ JSON OUT_DIR [--draws 2000] [--clustering component,primary]
                            [--share-curve]
Writes OUT_DIR/CALIBRATION.md and OUT_DIR/calibration_g7_1161.csv.

Item 1161b (2026-12-05): ``--clustering`` names the :func:`query_clusters`
rules of the cluster tests (b) and (c) (default ``component,primary``, the
1161 table; ``split`` and ``community`` are the 1161b rules).
``--share-curve`` writes ``CALIBRATION_1161b.md``, ``calibration_1161b.csv``
and ``calibration_1161b.png``: size (rate of p < 0.05 on the nulls) and
power (rate at planted mean shifts added to every null difference) of the
wild cluster test over ``'component'`` (old) and ``'split'`` (new), as a
function of the largest-component share:

* real: the 240 nulls with the CORUM complexes as given (largest component
  35 %) and with 2-member bridge complexes joining the largest components
  until the largest holds at least 50, 70 and 84 % of the queries (the data
  are unchanged; only the cluster map is coarsened);
* synthetic: ``--synthetic-nulls`` nulls of ``--synthetic-queries``
  queries; one component of share s made of a chain of 8-member complexes
  overlapping by 2, the rest standalone complexes of 2 to 8 members;
  ``d = sum of the complex effects (sd --synthetic-tau) + noise (sd
  --synthetic-sigma)``, seed ``1161200 + i``.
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


def bridged(queries, complexes, share):
    """``complexes`` plus 2-member bridges joining the largest components until one holds >= ``share``."""
    comp = oc.query_clusters(queries, complexes, "component")
    order = np.argsort(-np.bincount(comp), kind="stable")
    out = dict(complexes)
    first = {c: queries[int(np.flatnonzero(comp == c)[0])] for c in order}
    held = np.bincount(comp)[order[0]]
    for k, c in enumerate(order[1:]):
        if held / len(queries) >= share:
            break
        out[f"~bridge_{k:04d}"] = [first[order[0]], first[c]]
        held += np.bincount(comp)[c]
    return out


def synthetic_structure(n, share, seed=0):
    """Complexes of a synthetic CORUM: one chain component of ``share`` of ``n`` genes, the rest small."""
    genes = [f"g{i:05d}" for i in range(n)]
    big = max(8, int(round(share * n)))
    complexes, start = {}, 0
    while start + 2 < big:
        complexes[f"chain{start:05d}"] = genes[start:min(start + 8, big)]
        start += 6
    sizes, k, at = (2, 3, 4, 5, 6, 7, 8), 0, big
    while at < n:
        size = min(sizes[k % len(sizes)], n - at)
        complexes[f"solo{at:05d}"] = genes[at:at + size]
        at += size
        k += 1
    return genes, complexes


def synthetic_null(genes, complexes, i, tau, sigma):
    """One synthetic null: complex effects summed over memberships plus query noise."""
    rng = np.random.default_rng(1161200 + i)
    index = {g: j for j, g in enumerate(genes)}
    d = rng.normal(0, sigma, len(genes))
    for name in sorted(complexes):
        d[[index[g] for g in complexes[name]]] += rng.normal(0, tau)
    return d


#: The clusterings of the 1161b curve: old, new (chosen), and the Louvain-everywhere candidate.
CURVE_RULES = ("component", "split", "community")
RULE_LABEL = {"component": "old: component", "split": "new: split", "community": "candidate: community"}


def share_curve(a, queries, complexes, nulls, B, npz_name, md5):
    """Item 1161b: size and power of the wild test over 'component' and 'split' by largest share."""
    shifts = [0.0] + [float(x) for x in a.shifts.split(",") if x.strip()]
    shares = [float(x) for x in a.shares.split(",") if x.strip()]
    rows = []

    def run(source, target, cmap, ds, nq):
        comp = oc.query_clusters(nq, cmap, "component")
        in_largest = (comp == np.argmax(np.bincount(comp))).astype(float)
        for rule in CURVE_RULES:
            cl = oc.query_clusters(nq, cmap, rule)
            share = oc.largest_cluster_share(cl)
            for scenario, where in (("uniform", np.ones(len(nq))), ("largest component", in_largest)):
                for shift in shifts:
                    if scenario != "uniform" and shift == 0:
                        continue
                    ps = np.array([oc.per_query_cluster_test(d + shift * where, cl, B, i, "wild", "ignore")[3]
                                   for i, d in enumerate(ds)])
                    k = int((ps < 0.05).sum())
                    lo, hi = clopper_pearson(k, len(ds))
                    rows.append(dict(source=source, target_share=target, rule=rule, largest_share=share,
                                     n_clusters=int(cl.max()) + 1, scenario=scenario, shift=shift, k=k, n=len(ds),
                                     rate=k / len(ds), rate_lo=lo, rate_hi=hi, median_p=float(np.median(ps))))
                    print(rows[-1], flush=True)

    comp_share = oc.largest_cluster_share(oc.query_clusters(queries, complexes, "component"))
    run("real", round(comp_share, 2), complexes, list(nulls), queries)
    for share in shares:
        if share > comp_share + 0.01:
            run("real (bridged)", share, bridged(queries, complexes, share), list(nulls), queries)
    for share in shares:
        genes, cmap = synthetic_structure(a.synthetic_queries, share)
        ds = [synthetic_null(genes, cmap, i, a.synthetic_tau, a.synthetic_sigma) for i in range(a.synthetic_nulls)]
        run("synthetic", share, cmap, ds, genes)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out_dir, "calibration_1161b.csv"), index=False)
    figure(T, os.path.join(a.out_dir, "calibration_1161b.png"))
    write_1161b(T, a, B, npz_name, md5, len(nulls), len(queries))


def figure(T, path):
    """Size and power by largest component share: old, new and candidate clusterings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shifts = sorted(T["shift"].unique())
    panels = [(src, sc) for sc in ("uniform", "largest component") for src in ("real", "synthetic")]
    fig, axes = plt.subplots(len(panels), len(shifts), figsize=(1.9 * len(shifts), 1.9 * len(panels)),
                             sharey=True, squeeze=False)
    colours = {"component": "#7f7f7f", "split": "#1f77b4", "community": "#ff7f0e"}
    for r, (source, scenario) in enumerate(panels):
        sub = T[T.source.str.startswith(source) & ((T.scenario == scenario) | (T["shift"] == 0))]
        for c, shift in enumerate(shifts):
            ax = axes[r, c]
            if shift == 0 and scenario != "uniform":
                ax.axis("off")
                continue
            for rule in CURVE_RULES:
                s = sub[(sub["rule"] == rule) & (sub["shift"] == shift)].sort_values("target_share")
                ax.errorbar(s.target_share, 100 * s.rate,
                            yerr=[100 * (s.rate - s.rate_lo), 100 * (s.rate_hi - s.rate)],
                            marker="o", ms=2.5, lw=1, color=colours[rule], alpha=0.6, label=RULE_LABEL[rule])
            if shift == 0:
                ax.axhline(5, color="k", lw=0.5, ls="--")
            ax.axvline(oc.DOMINANT_CLUSTER_SHARE, color="r", lw=0.5, ls=":")
            title = "size" if shift == 0 else f"+{shift:g}, {'all' if scenario == 'uniform' else 'largest comp.'}"
            ax.set_title(f"{title} ({source})", fontsize=6)
            ax.tick_params(labelsize=5)
            if r == len(panels) - 1:
                ax.set_xlabel("largest component share", fontsize=6)
            if c == 0:
                ax.set_ylabel("p < 0.05 (%)", fontsize=6)
    axes[0, 0].legend(fontsize=5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_1161b(T, a, B, npz_name, md5, n_null, n_query):
    def pct(x):
        return f"{100 * x:.1f}"

    lines = ["# Item 1161b: CORUM query clusters without a dominant component", "",
             f"Made by `tools/calibrate_g7_1161.py --share-curve` from `{npz_name}` (md5 {md5}); {n_null} "
             f"gene-label permutation nulls, {n_query} query genes, B = {B}, seed = null index; synthetic: "
             f"{a.synthetic_nulls} nulls of {a.synthetic_queries} queries, tau {a.synthetic_tau}, sigma "
             f"{a.synthetic_sigma}. Test: `per_query_cluster_test(d + shift, clusters, B, i, 'wild')`; rate = "
             "share of nulls with p < 0.05 (Clopper-Pearson 95 % interval). Shift 0 is the size; a shift is "
             "added to every query difference of each null (planted effect) and the rate is the power. "
             "Old = `query_clusters(rule='component')`; new = `query_clusters(rule='split')` (components above "
             f"{oc.QUERY_CLUSTER_SHARE_CAP:.0%} of the queries cut into Louvain communities). "
             "`largest` = the largest cluster share the test sees.", "",
             "![size and power](calibration_1161b.png)", ""]
    shifts = sorted(T["shift"].unique())
    planted = [x for x in shifts if x > 0]
    head = "| source | component share | clustering | largest | clusters | size % [95 % CI] | " + \
        " | ".join(f"+{x:g} all" for x in planted) + " | " + \
        " | ".join(f"+{x:g} largest" for x in planted) + " |"
    lines += ["Power columns: `all` = the shift added to every query; `largest` = added only to the queries of "
              "the largest CORUM component (an effect carried by one component, as in the 1141 rescore). "
              "Rates in %.", "", head, "|" + "---|" * (6 + 2 * len(planted))]
    for (source, target, rule), g in T.groupby(["source", "target_share", "rule"], sort=False):
        size = g[g["shift"] == 0].iloc[0]
        cells = [f"{pct(size.rate)} [{pct(size.rate_lo)}, {pct(size.rate_hi)}]"]
        for scenario in ("uniform", "largest component"):
            h = g[g.scenario == scenario].set_index("shift")
            cells += [pct(h.loc[x].rate) for x in planted]
        lines.append(f"| {source} | {target:.2f} | {RULE_LABEL[rule]} | {pct(size.largest_share)} % | "
                     f"{int(size.n_clusters)} | " + " | ".join(cells) + " |")
    lines.append("")
    open(os.path.join(a.out_dir, "CALIBRATION_1161b.md"), "w").write("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz")
    ap.add_argument("json")
    ap.add_argument("out_dir")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--clustering", default="component,primary",
                    help="comma-separated query_clusters rules for the cluster tests (b) and (c)")
    ap.add_argument("--share-curve", action="store_true", help="write the item 1161b size/power curve")
    ap.add_argument("--shifts", default="0.001,0.002,0.005,0.01,0.02,0.05")
    ap.add_argument("--shares", default="0.2,0.35,0.5,0.7,0.84")
    ap.add_argument("--synthetic-nulls", type=int, default=240)
    ap.add_argument("--synthetic-queries", type=int, default=800)
    ap.add_argument("--synthetic-tau", type=float, default=0.005)
    ap.add_argument("--synthetic-sigma", type=float, default=0.015)
    a = ap.parse_args(argv)
    rules = [r.strip() for r in a.clustering.split(",") if r.strip()]
    bad = [r for r in rules if r not in oc.QUERY_CLUSTER_RULES]
    if bad:
        ap.error(f"--clustering: unknown rules {bad}; choose from {list(oc.QUERY_CLUSTER_RULES)}")
    z = np.load(a.npz)
    meta = json.load(open(a.json))
    queries = [str(q) for q in z["query_genes"]]
    nulls = z["null_ap_M"] - z["null_ap_BF"]
    obs = z["obs_ap_M"] - z["obs_ap_BF"]
    n_null, B = nulls.shape[0], int(a.draws)
    complexes = meta["complexes_ge2_scored_members"]
    clusters = {rule: oc.query_clusters(queries, complexes, rule) for rule in oc.QUERY_CLUSTER_RULES}
    if a.share_curve:
        os.makedirs(a.out_dir, exist_ok=True)
        share_curve(a, queries, complexes, nulls, B, os.path.basename(a.npz),
                    hashlib.md5(open(a.npz, "rb").read()).hexdigest())
        return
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

    for rule in rules:
        cl = clusters[rule]
        ps = [oc.per_query_cluster_test(nulls[i], cl, B, i, "pairs")[3] for i in range(n_null)]
        add(f"(b) pairs cluster bootstrap, {rule}", "pairs", rule, ps, *oc.per_query_cluster_test(obs, cl, B, 0, "pairs"))
    for rule in rules:
        cl = clusters[rule]
        ps = [oc.two_level_p(bootstrap_t(nulls[i], cl, B, i)) for i in range(n_null)]
        dr = bootstrap_t(obs, cl, B, 0)
        add(f"(c) studentised cluster bootstrap-t, {rule}", "bootstrap-t", rule, ps, float(obs.mean()),
            float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5)), oc.two_level_p(dr),
            "cluster bootstrap-t (report only)", "query_cluster")
    for rule in rules:
        cl = clusters[rule]
        ps = [oc.per_query_cluster_test(nulls[i], cl, B, i, "wild", "ignore")[3] for i in range(n_null)]
        add(f"(c) wild cluster bootstrap, {rule}", "wild", rule, ps,
            *oc.per_query_cluster_test(obs, cl, B, 0, "wild", "ignore"))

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
             f"complexes sharing members ({int(clusters['component'].max()) + 1} clusters); `split` = components, "
             f"those above {oc.QUERY_CLUSTER_SHARE_CAP:.0%} of the queries cut into Louvain communities "
             f"({int(clusters['split'].max()) + 1} clusters, item 1161b); `community` = Louvain communities of "
             f"the whole co-membership graph ({int(clusters['community'].max()) + 1} clusters).", "",
             "| test | k/n | rate % [95 % CI] | rate <= 5 % | observed delta | observed 95 % CI | observed p |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = "-" if not np.isfinite(r["obs_lo"]) else f"[{r['obs_lo']:.5f}, {r['obs_hi']:.5f}]"
        lines.append(f"| {r['test']} | {r['k']}/{r['n']} | {pct(r['rate'])} [{pct(r['rate_lo'])}, {pct(r['rate_hi'])}] | "
                     f"{'yes' if r['calibrated'] else 'no'} | {r['obs_delta']:.5f} | {ci} | {r['obs_p']:.4f} |")
    lines += ["", "Chosen for G7 (spacr.ops_clusters.ENDPOINT_TESTS['g7_map']): "
              f"`{oc.ENDPOINT_TESTS['g7_map']}`: the draw-based test with rate <= 5 % and the most power "
              "(item 1161b replaced rule 'component' by 'split'; see CALIBRATION_1161b.md). "
              "(a) is at 5 % by construction "
              "(a leave-one-out rank among exchangeable nulls) and tests the no-structure null, without "
              "an interval; it stays report only.", ""]
    open(os.path.join(a.out_dir, "CALIBRATION.md"), "w").write("\n".join(lines))
    print("wrote", csv)


if __name__ == "__main__":
    main()
