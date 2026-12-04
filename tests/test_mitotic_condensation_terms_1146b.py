"""Item 1146b: condensation terms for ``mitotic_calls``.

On Funk plate A the item 1136 DNA and area rule was sensitive but not
specific: bright interphase nuclei passed it, so ribosome knockouts scored
like mitotic-arrest knockouts. A rule may now add condensation terms
(texture, cv, solidity, halo), each a robust z against the group.

Checked on synthetic cells: the default is the item 1136 rule bit for bit;
each term keeps condensed mitotic nuclei and drops bright interphase ones;
terms combine with '+'; thresholds can be set; the term columns are found
under OPS names and Measure names (the smallest homogeneity distance); an
unknown term or an absent column is refused; and the OPS settings reach the
call through ``_ph_mitotic`` and ``_ph_mitotic_inputs``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr.gene_measurement_compare import (MITOTIC_TERM_Z, MITOTIC_TERMS,
                                            mitotic_calls, mitotic_rule_terms,
                                            mitotic_term_columns)

DNA = "nucleus_dapi_mean_intensity"


def _cells(seed=0, n_inter=4000, n_bright=200, n_mitotic=100, well=1):
    """Interphase, bright interphase (G2-like) and mitotic nuclei.

    Bright interphase and mitotic nuclei share high DNA and small area, so
    the DNA and area rule calls both; only mitotic nuclei are evenly filled
    (high homogeneity), uniformly bright (low cv), less convex and glow
    into the cytoplasm.
    """
    rng = np.random.default_rng(seed)

    def block(kind, n, dna, area, homog, cv, solid, halo):
        return pd.DataFrame({
            "well": well, "kind": kind,
            DNA: rng.normal(dna, 0.08 * dna, n),
            "nucleus_area": rng.normal(area, 0.1 * area, n),
            "nucleus_dapi_homogeneity_distance_2": rng.normal(homog, 0.03, n),
            "nucleus_dapi_homogeneity_distance_8": rng.normal(0.2, 0.03, n),
            "nucleus_dapi_cv_intensity": rng.normal(cv, 0.02, n),
            "nucleus_solidity": rng.normal(solid, 0.01, n),
            "cytoplasm_dapi_mean_intensity": rng.normal(halo, 0.1 * halo, n)})

    return pd.concat([
        block("interphase", n_inter, 9000, 550, 0.22, 0.25, 0.96, 300),
        block("bright", n_bright, 16000, 420, 0.22, 0.25, 0.96, 320),
        block("mitotic", n_mitotic, 16000, 330, 0.45, 0.17, 0.90, 900),
    ], ignore_index=True)


def test_default_is_the_1136_rule():
    cells = _cells()
    default = mitotic_calls(cells, dna=DNA, area="nucleus_area")
    explicit = mitotic_calls(cells, dna=DNA, area="nucleus_area",
                             method="dna_area")
    pd.testing.assert_series_equal(default, explicit)
    assert default[cells.kind == "bright"].mean() > 0.5
    assert default[cells.kind == "mitotic"].mean() > 0.9


@pytest.mark.parametrize("term", sorted(MITOTIC_TERMS))
def test_each_term_drops_bright_interphase_and_keeps_mitotic(term):
    cells = _cells()
    old = mitotic_calls(cells, dna=DNA, area="nucleus_area")
    two_sd = {t: 2.0 * MITOTIC_TERMS[t][0] for t in MITOTIC_TERMS}
    new = mitotic_calls(cells, dna=DNA, area="nucleus_area", method=term,
                        term_z=two_sd)
    assert not (new & ~old).any()
    assert new[cells.kind == "mitotic"].mean() > 0.85
    assert new[cells.kind == "bright"].mean() < 0.1


def test_terms_combine_and_thresholds_are_settings():
    cells = _cells()
    one = mitotic_calls(cells, dna=DNA, area="nucleus_area", method="texture")
    both = mitotic_calls(cells, dna=DNA, area="nucleus_area",
                         method="texture+cv")
    assert not (both & ~one).any()
    strict = mitotic_calls(cells, dna=DNA, area="nucleus_area",
                           method="texture", term_z={"texture": 40.0})
    assert strict.sum() == 0
    assert mitotic_rule_terms("Texture + CV") == ("texture", "cv")
    assert set(MITOTIC_TERM_Z) == set(MITOTIC_TERMS)


def test_columns_follow_ops_and_measure_names():
    ops = mitotic_term_columns(DNA, list(_cells().columns), tuple(MITOTIC_TERMS))
    assert ops == {"texture": "nucleus_dapi_homogeneity_distance_2",
                   "cv": "nucleus_dapi_cv_intensity",
                   "solidity": "nucleus_solidity",
                   "halo": "cytoplasm_dapi_mean_intensity"}
    measure = ["nucleus_channel_0_mean_intensity", "nucleus_area",
               "nucleus_channel_0_homogeneity_distance_16",
               "nucleus_channel_0_homogeneity_distance_8",
               "nucleus_channel_0_homogeneity_distance_32",
               "nucleus_channel_0_cv_intensity", "nucleus_solidity",
               "cytoplasm_channel_0_mean_intensity"]
    found = mitotic_term_columns("nucleus_channel_0_mean_intensity", measure,
                                 tuple(MITOTIC_TERMS))
    assert found["texture"] == "nucleus_channel_0_homogeneity_distance_8"
    assert found["halo"] == "cytoplasm_channel_0_mean_intensity"


def test_unknown_terms_and_absent_columns_are_refused():
    cells = _cells()
    with pytest.raises(ValueError, match="mitotic rule"):
        mitotic_calls(cells, dna=DNA, area="nucleus_area", method="granularity")
    with pytest.raises(ValueError, match="needs column"):
        mitotic_calls(cells.drop(columns=["nucleus_solidity"]), dna=DNA,
                      area="nucleus_area", method="solidity")


def test_ops_settings_reach_the_call():
    from spacr import ops_engine
    from spacr.ops_settings import ops_defaults

    defaults = ops_defaults()
    assert defaults["ops_mitotic_rule"] == "dna_area"
    assert defaults["ops_mitotic_term_z"] is None
    cells = _cells()
    cells["site"] = 1
    cells["label"] = np.arange(len(cells))
    base = {**defaults, "ops_mitotic_source": "rule"}
    old = ops_engine._ph_mitotic(cells, base, db="", plate="P", wells=[1],
                                 dna_column=DNA)
    new = ops_engine._ph_mitotic(cells, {**base, "ops_mitotic_rule": "texture"},
                                 db="", plate="P", wells=[1], dna_column=DNA)
    kinds = cells.kind.to_numpy()
    assert old[kinds == "bright"].mean() > 0.5
    assert new[kinds == "bright"].mean() < 0.1
    assert new[kinds == "mitotic"].mean() > 0.85
    none = ops_engine._ph_mitotic(
        cells, {**base, "ops_mitotic_rule": "texture",
                "ops_mitotic_term_z": '{"texture": 40}'},
        db="", plate="P", wells=[1], dna_column=DNA)
    assert not none.any()
    with pytest.raises(ValueError):
        ops_engine._ph_mitotic(cells, {**base, "ops_mitotic_term_z": {"cv": 1}},
                               db="", plate="P", wells=[1], dna_column=DNA)
    dna, inputs, _model = ops_engine._ph_mitotic_inputs(
        list(cells.columns), {**base, "ops_ph_channels": ["DAPI"],
                              "ops_mitotic_rule": "texture+halo"})
    assert dna == DNA
    assert inputs == [DNA, "nucleus_area",
                      "nucleus_dapi_homogeneity_distance_2",
                      "cytoplasm_dapi_mean_intensity"]
