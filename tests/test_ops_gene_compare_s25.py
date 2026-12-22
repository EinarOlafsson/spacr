"""Gene-level genotype comparison (Fig 2, supplement S25, item 1121c) in spacr.ops_decode.

Synthetic tests of each rule, then two reproductions of the paper session's
CP186A evidence (skipped where the evidence folders are absent):

* the pooled S25 same-gene agreement and silver wrong-gene rates, with their
  site-bootstrap intervals, from the stored per-site score tables;
* the silver set and k0 calls of W1 site 7 rebuilt from the run's reads, the
  spaCR masks and the CellProfiler foci.
"""
import glob
import os

import numpy as np
import pandas as pd
import pytest

from spacr import ops_decode as D

H = "/media/carruthers/mnt2/spacr/evidence/fig2_periscope_on_spacr/"
RUN = "/nas_mnt/carruthers/Einar/periscope_ops/CP186A/Well%d/out/"
LIBF = ("/nas_mnt/carruthers/archive/periscope_cpg0021/workspace/metadata/"
        "20200805_A549_WG_Screen/Barcodes.csv")


def _reads(cells, guides, genes, status="exact", level="guide"):
    return pd.DataFrame({"cell": cells, "guide": guides, "gene": genes,
                         "status": status, "level": level})


def test_single_gene_rule():
    assert D.is_single_gene(None, "A")
    assert D.is_single_gene("", "A")
    assert D.is_single_gene("A", "A")
    assert not D.is_single_gene("A|B", "A")
    assert not D.is_single_gene("B", "A")
    got = D.single_gene_calls([True, True, False, True], ["A", "A", "A", "B"],
                              ["A", "A|B", "A", None])
    assert got.tolist() == [True, False, False, True]


def test_exact_read_genes_keeps_exact_library_reads_in_cells():
    r = pd.concat([_reads([1, 1, 2], ["g1", "g2", "g3"], ["B", "A", "C"]),
                   _reads([2], ["g4"], ["D"], status="corrected"),
                   _reads([0], ["g5"], ["E"]),
                   _reads([3], [None], [None], level="decoy")], ignore_index=True)
    got = D.exact_read_genes(r).to_dict()
    assert got == {1: "A|B", 2: "C"}


def test_same_gene_agreement_counts_both_single_only():
    both, same = D.same_gene_agreement([True, True, True, False], ["A", "A", "B", "A"],
                                       [True, True, False, True], ["A", "B", "B", "A"])
    assert both.tolist() == [True, True, False, False]
    assert same.tolist() == [True, False, False, False]


def test_ratio_bootstrap_value_and_interval():
    out = D.ratio_bootstrap([1, 2, 3], [10, 10, 10], reps=500, seed=1)
    assert out["value"] == pytest.approx(20.0)
    assert out["num"] == 6 and out["den"] == 30
    assert out["lo"] <= out["value"] <= out["hi"]
    empty = D.ratio_bootstrap([], [])
    assert np.isnan(empty["value"])


def test_silver_candidates_rules():
    rows = [_reads([1] * 5, ["g1"] * 5, ["A"] * 5),                     # silver
            _reads([2] * 4, ["g1"] * 4, ["A"] * 4),                     # too few
            _reads([3] * 6, ["g1"] * 6, ["A"] * 6), _reads([3], ["g2"], ["B"]),   # another code
            _reads([4] * 5, [None] * 5, [None] * 5, level="decoy"),     # decoy only
            _reads([5] * 5, ["g1"] * 5, ["A"] * 5, status="corrected")]  # not exact
    got = D.gene_silver_candidates(pd.concat(rows, ignore_index=True))
    assert got.index.tolist() == [1]
    assert got.loc[1, "guide"] == "g1" and got.loc[1, "n"] == 5


def _grid_mask():
    mask = np.zeros((300, 300), np.int32)
    mask[120:140, 100:120] = 1        # centre cell
    mask[120:140, 123:140] = 2        # 3 px away
    mask[120:140, 190:210] = 3        # far
    mask[2:20, 2:20] = 4              # at the border
    return mask


def test_silver_set_edge_neighbour_and_arm_agreement():
    mask = _grid_mask()
    cand = pd.DataFrame({"guide": ["g1", "g1", "g1"]}, index=pd.Index([1, 3, 4], name="cell"))
    out = D.gene_silver_set(mask, {"a": cand}, {"a": {}})
    assert out.cell.tolist() == [1, 3]                       # 4 is within 50 px of the border
    out = D.gene_silver_set(mask, {"a": cand}, {"a": {2: "g9"}})
    assert out.cell.tolist() == [3]                          # 1's neighbour calls another guide
    out = D.gene_silver_set(mask, {"a": cand}, {"a": {2: "g1"}})
    assert out.cell.tolist() == [1, 3]                       # same guide is no conflict
    other = pd.DataFrame({"guide": ["g1", "g2"]}, index=pd.Index([1, 3], name="cell"))
    out = D.gene_silver_set(mask, {"a": cand, "b": other}, {"a": {}, "b": {}})
    assert out.cell.tolist() == [1]                          # arms must agree on the guide


def test_silver_wrong_gene():
    got = D.silver_wrong_gene(["g1", "g2", None, "g3"], [False, False, False, True],
                              ["A", "B", None, "C"], ["A", "A", "A", "A"])
    assert got.tolist() == [False, True, False, False]


# --- reproductions of the paper session's CP186A evidence -------------------------------

needs_s25 = pytest.mark.skipif(not os.path.isfile(H + "TABLE_S25.csv"),
                               reason="S25 evidence folder not on this machine")


@needs_s25
def test_reproduces_s25_pooled_same_gene_and_silver():
    sel = [tuple(map(int, line.split())) for line in open(H + "work/selected_sites.txt") if line.strip()]
    units = sorted(sel)
    cells = {u: pd.read_parquet(H + "work/scores/W%d/site%03d.parquet" % u) for u in units}
    silver = {}
    for w, s in units:
        f = H + "work/scores/W%d/silver%03d.parquet" % (w, s)
        v = pd.read_parquet(f) if os.path.isfile(f) else pd.DataFrame()
        if len(v):
            silver[(w, s)] = v
    want = pd.read_csv(H + "TABLE_S25.csv")
    want = want[want.wells == "pooled"].set_index("arm")

    both_n, same_n = [], []
    for u in units:
        P = cells[u]
        single = {}
        for p in ("sp", "pc"):
            real = D.gene_flags(P[p + "_called"]) & ~D.gene_flags(P[p + "_decoy"])
            single[p] = D.single_gene_calls(real, P[p + "_gene"], P[p + "_exact_genes"])
        both, same = D.same_gene_agreement(single["sp"], P.sp_gene, single["pc"], P.pc_gene)
        both_n.append(both.sum())
        same_n.append(same.sum())
    keep = [i for i, b in enumerate(both_n) if b > 0]
    got = D.ratio_bootstrap(np.array(same_n)[keep], np.array(both_n)[keep])
    row = want.loc["PERISCOPE chain on spaCR masks"]
    assert got["den"] == row.n_both_single
    assert got["value"] == pytest.approx(row.same_gene_as_spacr_pct, abs=1e-9)
    assert got["lo"] == pytest.approx(row.same_gene_lo, abs=1e-9)
    assert got["hi"] == pytest.approx(row.same_gene_hi, abs=1e-9)

    sunits = sorted(silver)
    for arm, p in (("spaCR", "sp"), ("PERISCOPE chain on spaCR masks", "pc")):
        wrong = [D.silver_wrong_gene(silver[u][p + "_k0_guide"], silver[u][p + "_k0_decoy"],
                                     silver[u][p + "_k0_gene"], silver[u].silver_gene).sum()
                 for u in sunits]
        got = D.ratio_bootstrap(wrong, [len(silver[u]) for u in sunits])
        assert got["den"] == want.loc[arm, "n_silver"]
        assert got["value"] == pytest.approx(want.loc[arm, "silver_wrong_pct"], abs=1e-9)
        assert got["lo"] == pytest.approx(want.loc[arm, "silver_wrong_lo"], abs=1e-9)
        assert got["hi"] == pytest.approx(want.loc[arm, "silver_wrong_hi"], abs=1e-9)


needs_site = pytest.mark.skipif(
    not (os.path.isfile(H + "work/run/W1/s7/out/Foci.csv")
         and os.path.isfile(RUN % 1 + "results/ops_prefix/reads_CP186A_W1.parquet")
         and os.path.isfile(LIBF)),
    reason="CP186A W1 site 7 evidence inputs not on this machine")


@needs_site
def test_rebuilds_w1_site7_silver_set_and_k0():
    import json

    from spacr import ops_prefix as P

    w, s = 1, 7
    lf = pd.read_csv(RUN % w + "results/ops_prefix/label_frame_CP186A_W1.csv").set_index("site")
    a, b = int(lf.loc[s, "dy"]), int(lf.loc[s, "dx"])
    cm = np.load(RUN % w + "W1/phenotype_masks/site-%d.npz" % s)["cells"]
    mask = np.zeros_like(cm)
    n = cm.shape[0]
    mask[max(a, 0):n + min(a, 0), max(b, 0):n + min(b, 0)] = \
        cm[max(-a, 0):n - max(a, 0), max(-b, 0):n - max(b, 0)]
    mask = mask.astype(np.int64)
    st = json.load(open(RUN % w + "results/ops_prefix/quality_classes.json"))["settings"]
    sp_rule = dict(min_reads=st["ops_quality_min_reads"],
                   minority_min_reads=st["ops_prefix_minority_min_reads"])
    pc_rule = dict(min_reads=st["ops_quality_min_reads"], minority_min_reads=0)
    rd = pd.read_parquet(RUN % w + "results/ops_prefix/reads_CP186A_W1.parquet",
                         columns=["site", "y", "x", "cell", "read", "key", "prefix", "distance",
                                  "status", "guide", "gene", "level", "quality"])
    r = rd[rd.site == s].copy()
    lib = P.spacer_prefix_library(pd.read_csv(LIBF), sequence_col="sgRNA",
                                  gene_col="gene_symbol", prefix_length=12)
    mlib = P.prefix_decoy_library(lib, 4, 1)
    f = pd.read_csv(H + "work/run/W1/s7/out/Foci.csv",
                    usecols=["Location_Center_X", "Location_Center_Y", "Barcode_BarcodeCalled"])
    yy = np.clip(np.round(f.Location_Center_Y.to_numpy()).astype(int), 0, n - 1)
    xx = np.clip(np.round(f.Location_Center_X.to_numpy()).astype(int), 0, n - 1)
    q = P.match_prefix_reads(f.Barcode_BarcodeCalled.astype(str).tolist(), mlib,
                             max_distance=1).assign(cell=mask[yy, xx], y=yy, x=xx)
    sp = D.prefix_cell_recall(r, **sp_rule)
    pc = D.prefix_cell_recall(q, **pc_rule)

    # the per-cell calls agree with the stored site table
    want = pd.read_parquet(H + "work/scores/W1/site%03d.parquet" % s).set_index("cell")
    for tag, c in (("sp", sp), ("pc", pc)):
        c = c.set_index("cell")
        idx = want.index.intersection(c.index)
        assert (D.gene_flags(c.loc[idx, "called"]) == D.gene_flags(want.loc[idx, tag + "_called"])).all()
        g = want.loc[idx, tag + "_gene"].astype(str).to_numpy()
        assert (c.loc[idx, "gene"].astype(str).to_numpy() == g).all()

    callmap = {arm: dict(zip(c.cell, np.where(D.gene_flags(c.called) & ~D.gene_flags(c.decoy), c.guide, None)))
               for arm, c in (("sp", sp), ("pc", pc))}
    cand = {"sp": D.gene_silver_candidates(r), "pc": D.gene_silver_candidates(q)}
    silver = D.gene_silver_set(mask, cand, callmap)
    want_v = pd.read_parquet(H + "work/scores/W1/silver%03d.parquet" % s)
    assert silver.cell.tolist() == want_v.cell.tolist()
    assert silver.guide.tolist() == want_v.silver_guide.tolist()
    for tag, reads, rule in (("sp", r, sp_rule), ("pc", q, pc_rule)):
        k0 = D.silver_k0_calls(reads, silver, **rule)
        assert k0.k0_guide.tolist() == want_v[tag + "_k0_guide"].tolist()
        assert k0.k0_gene.tolist() == want_v[tag + "_k0_gene"].tolist()
        assert k0.k0_decoy.tolist() == D.gene_flags(want_v[tag + "_k0_decoy"]).tolist()
