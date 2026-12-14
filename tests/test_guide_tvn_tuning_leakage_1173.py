"""Item 1173: the automatic guide-level whitening epsilon is never tuned on the pairs that score the profiles.

* ``ops_profile_guide_tvn_whiten_epsilon`` ``'auto'`` with the default
  ``ops_profile_guide_tvn_tuning`` ``'guide_replicates'`` chooses on how well
  two guides of the same gene agree: no known-biology loader runs;
* on a planted case (control-quiet axes that targeting guides are noisy on)
  it picks a regularising epsilon and recovers the planted complexes;
* settings schema 1161: files stamped before keep ``'known_pairs'`` and choose
  what they chose;
* ``'known_pairs'``, the scoring references as the tuning set, warns; any
  other tuning value (a reference name) is refused;
* a fixed epsilon is used as given; the record names the criterion.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from spacr import ops_cluster_search as ocs
from spacr import ops_tvn as T
from spacr import settings as S
from spacr.cluster_search import KnownBiology
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS, ops_defaults

N_CX, SIZE = 12, 6


def _planted(seed=0, guides=4, d=20, n_nt=60, quiet=8):
    """Guide and gene rows of planted complexes; the last ``quiet`` axes barely vary in the controls but are noisy
    in the targeting guides, so whitening them without an epsilon blows that noise up."""
    rng = np.random.default_rng(seed)
    pcs = [f"PC_{j}" for j in range(d)]
    ctrl = np.ones(d)
    ctrl[-quiet:] = 0.05
    extra = np.zeros(d)
    extra[-quiet:] = 0.6
    signal = np.r_[np.ones(d - quiet), np.zeros(quiet)]
    out = []
    for c in range(N_CX):
        centre = rng.standard_normal(d) * signal
        for m in range(SIZE):
            own = centre + rng.standard_normal(d) * 0.3 * signal
            for k in range(guides):
                out.append((f"G{c}_{m}_g{k}", f"G{c}_{m}", 20,
                            *(own + rng.standard_normal(d) * np.sqrt(ctrl ** 2 + extra ** 2))))
    for k in range(n_nt):
        out.append((f"nt{k}", f"nontargeting_nt{k}", 40, *(rng.standard_normal(d) * ctrl)))
    guide_rows = pd.DataFrame(out, columns=["guide", "gene", "n_cells", *pcs])
    grouped = guide_rows.groupby("gene", sort=True)
    gene_rows = grouped[pcs].median()
    gene_rows.insert(0, "n_cells", grouped.n_cells.sum())
    return gene_rows.reset_index(), guide_rows, pcs


def _known_biology(names):
    names = list(names)
    index = {n: i for i, n in enumerate(names)}
    pairs = np.array([(index[f"G{c}_{a}"], index[f"G{c}_{b}"]) for c in range(N_CX) for a in range(SIZE)
                      for b in range(a + 1, SIZE)])
    train = np.array([ocs._parity(n) for n in names])
    return KnownBiology({"CORUM": (pairs, np.ones(len(pairs), bool))}, {}, train=train, evaluate=~train)


def _pair_auroc(gene_rows):
    """AUROC of every planted pair over degree-matched decoys, by cosine of the gene rows (the scored metric)."""
    rows = gene_rows[~gene_rows.gene.str.startswith("nontargeting")]
    kb = _known_biology(rows.gene)
    test = ocs._pair_test(ocs._known_pairs(kb), np.ones(len(rows), bool), 0)
    return ocs._test_auroc(rows.filter(like="PC_").to_numpy(), test)


def _forbid_known_biology(monkeypatch):
    from spacr import ops_reference

    def refuse(*_a, **_k):
        raise AssertionError("the scoring references were read while tuning the guide-level whitening")
    for name in ("build_known_biology", "choose_whitening", "_known_pairs", "_pair_test"):
        monkeypatch.setattr(ocs, name, refuse)
    for name in dir(ops_reference):
        if name.startswith(("load_", "read_")) and callable(getattr(ops_reference, name)):
            monkeypatch.setattr(ops_reference, name, refuse)


def test_auto_never_reads_the_scoring_pair_sets(monkeypatch, tmp_path):
    genes, guides, pcs = _planted()
    settings = {**ops_defaults({}), "ops_profile_guide_tvn": True, "ops_reference_dir": str(tmp_path)}
    assert settings["ops_profile_guide_tvn_whiten_epsilon"] == "auto"
    assert settings["ops_profile_guide_tvn_tuning"] == "guide_replicates"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        options = T.guide_tvn_options(settings)
    assert options["criterion"] == "guide_replicates" and options["known_biology"] is None
    _forbid_known_biology(monkeypatch)
    g2, u2, record = T._guide_level_tvn(genes, guides, pcs, T.profile_recipe({"agg": "guide"}), "nontargeting",
                                        options)
    assert record["mode"] == "auto" and record["criterion"] == "guide_replicates"
    assert record["uses_scoring_references"] is False and record["reason"] == "chosen by data"
    assert record["replicate_pairs"] == N_CX * SIZE * 6
    assert np.isfinite(g2.filter(like="PC_").to_numpy()).all()


def test_auto_picks_a_regularising_epsilon_on_a_planted_case():
    genes, guides, pcs = _planted()
    recipe = T.profile_recipe({"agg": "guide"})
    g_auto, _, record = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting",
                                           {"whiten_epsilon": None, "criterion": "guide_replicates"})
    g_zero, _, _ = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting", {"whiten_epsilon": 0.0})
    assert record["whiten_epsilon"] > 0
    controls = record["controls"]
    assert record["best"]["replicate_auroc"] > 0.8 > controls["unregularised_auroc"]
    assert abs(controls["shuffled_guides_auroc"] - 0.5) < 0.1
    assert _pair_auroc(g_auto) > 0.9 and _pair_auroc(g_zero) < 0.7
    assert {r["components"] for r in record["grid"]} <= {20, 10, 4, 2}
    assert all("dev_auroc" not in r and "heldout_auroc" not in r for r in record["grid"])


def test_replicate_choice_leaves_its_input_untouched():
    genes, guides, pcs = _planted()
    x = np.vstack([guides[pcs].to_numpy(float), genes[pcs].to_numpy(float)])
    before = x.copy()
    control = np.concatenate([guides.gene.str.startswith("nontargeting").to_numpy(), np.zeros(len(genes), bool)])
    target = np.concatenate([~control[:len(guides)], np.zeros(len(genes), bool)])
    ocs.choose_whitening_by_replicates(x, control, target, guides.gene.to_numpy()[target[:len(guides)]], n_pc=20,
                                       boot=20)
    assert np.array_equal(x, before)


def test_too_few_replicates_fall_back_to_the_cell_level_default():
    genes, guides, pcs = _planted()
    one_guide = guides[guides.guide.str.endswith("_g0") | guides.gene.str.startswith("nontargeting")]
    _, _, record = T._guide_level_tvn(genes, one_guide, pcs, T.profile_recipe(), "nontargeting",
                                      {"whiten_epsilon": None})
    assert record["criterion"] == "guide_replicates" and record["whiten_epsilon"] == ocs.WHITEN_FALLBACK[0]
    assert "same-gene guide pairs" in record["reason"]


def test_old_stamp_reproduces_the_old_value():
    assert S.SETTINGS_SCHEMA_VERSION >= 1161
    assert S.DEFAULT_CHANGES[1161] == {"ops_profile_guide_tvn_tuning": "known_pairs"}
    assert max(k for k in S.DEFAULT_CHANGES if k not in (1161, 1162, 1163, 1164, 1165, 1166, 1168, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1177, 1179, 1181, 1182, 1183)) < 1161
    old = {"plate": "P1", "ops_profile_guide_tvn": True}
    S._fold_older_defaults(old, 1160)
    assert old["ops_profile_guide_tvn_tuning"] == "known_pairs"
    new = {"plate": "P1"}
    S._fold_older_defaults(new, S.SETTINGS_SCHEMA_VERSION)
    assert "ops_profile_guide_tvn_tuning" not in new
    genes, guides, pcs = _planted()
    with pytest.warns(UserWarning, match="optimistically biased"):
        options = T.guide_tvn_options(ops_defaults(old))
    assert options["criterion"] == "known_pairs" and options["known_biology"] is not None
    options["known_biology"] = _known_biology
    recipe = T.profile_recipe({"agg": "guide"})
    g_old, _, record = T._guide_level_tvn(genes, guides, pcs, recipe, "nontargeting", options)
    assert record["criterion"] == "known_pairs" and record["uses_scoring_references"] is True
    assert "optimistically biased" in record["warning"]
    control = guides.gene.str.startswith("nontargeting").to_numpy()
    x = np.vstack([guides[pcs].to_numpy(float), genes[pcs].to_numpy(float)])
    reference = np.concatenate([control, np.zeros(len(genes), bool)])
    target = np.concatenate([np.zeros(len(guides), bool), ~genes.gene.str.startswith("nontargeting").to_numpy()])
    kb = _known_biology(genes.gene[target[len(guides):]])
    want = ocs.choose_whitening(x, reference, target, kb, n_pc=len(pcs), seed=0)
    assert (record["whiten_epsilon"], record["components"]) == (want["whiten_epsilon"], want["components"])
    assert record["grid"] == want["grid"]
    w = ocs._whiten(x, reference, want["components"], want["whiten_epsilon"])
    out = [f"PC_{j}" for j in range(w.shape[1])]
    medians = pd.DataFrame(w[:len(guides)], columns=out).groupby(guides.gene.to_numpy()).median()
    assert np.allclose(g_old[out].to_numpy(), medians.loc[g_old.gene].to_numpy())


def test_scoring_references_as_the_tuning_set_warn_and_other_sets_are_refused():
    base = {"ops_profile_guide_tvn": True}
    with pytest.warns(UserWarning, match="CORUM and STRING"):
        T.guide_tvn_options({**base, "ops_profile_guide_tvn_tuning": "known_pairs"})
    for value in ("CORUM", "STRING", "corum.tsv"):
        with pytest.raises(ValueError, match="never tuned on a reference set"):
            T.guide_tvn_options({**base, "ops_profile_guide_tvn_tuning": value})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fixed = T.guide_tvn_options({**base, "ops_profile_guide_tvn_tuning": "known_pairs",
                                     "ops_profile_guide_tvn_whiten_epsilon": 2.0})
    assert fixed["whiten_epsilon"] == 2.0 and fixed["known_biology"] is None
    assert T.guide_tvn_criterion("") == "guide_replicates" and T.guide_tvn_criterion(None) == "guide_replicates"


def test_fixed_epsilon_is_unchanged_and_recorded():
    genes, guides, pcs = _planted()
    _, _, record = T._guide_level_tvn(genes, guides, pcs, T.profile_recipe(), "nontargeting",
                                      {"whiten_epsilon": 3.0, "criterion": "guide_replicates"})
    assert record["mode"] == "fixed" and record["criterion"] == "fixed"
    assert record["whiten_epsilon"] == 3.0 and record["components"] == 20


def test_setting_is_documented():
    assert OPS_DEFAULTS["ops_profile_guide_tvn_tuning"] == "guide_replicates"
    tip = OPS_TOOLTIPS["ops_profile_guide_tvn_tuning"]
    assert tip.startswith("(str) - ") and "1161" in tip and "known_pairs" in tip and "1173" in tip
    assert "CORUM" not in OPS_TOOLTIPS["ops_profile_guide_tvn_whiten_epsilon"]
