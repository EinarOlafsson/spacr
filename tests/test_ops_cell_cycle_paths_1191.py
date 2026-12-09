"""Item 1191: ``spacr.ops_cell_cycle`` on the argument checks and rules its model tests skip.

Small tables and the real helpers; no model is trained here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import ops_cell_cycle as cc


def test_a_failed_stage_collapses_up_its_parent_chain():
    assert cc.collapse_stage("metaphase", ["metaphase"]) == "mitotic"
    assert cc.collapse_stage("metaphase", ["metaphase", "mitotic"]) == "G2/M"
    assert cc.collapse_stage("metaphase", []) == "metaphase"
    assert cc.collapse_stage("interphase", ["interphase"]) == "interphase"
    assert cc.screen_collapses({"p1": ["S"], "p2": ["G1", "S"]}) == ["G1", "S"]
    assert cc.screen_collapses({}) == []


def test_a_check_verdict_is_true_false_or_skipped():
    assert cc._verdict(None) is None and cc._verdict(float("nan")) is None
    assert cc._verdict(True) is True and cc._verdict(0) is False and cc._verdict(np.bool_(True)) is True


def test_unknown_stage_names_are_refused_with_the_allowed_ones():
    assert cc._encode(["interphase", "artefact"]).tolist() == [0, 6]
    with pytest.raises(ValueError, match="must be one of"):
        cc._encode(["interphase", "late"])
    with pytest.raises(ValueError, match="ops_cell_cycle_tabular must be one of"):
        cc._learner("forest", 0)


def test_a_cell_table_without_a_feature_of_the_dna_channel_is_refused():
    with pytest.raises(ValueError, match="no feature of the DNA channel 'dapi'"):
        cc._features(["cell_area", "other"], "dapi", None)


def test_a_table_without_wells_is_normalised_as_one_population():
    cells = pd.DataFrame({"nucleus_dapi_mean": [1.0, 2.0, 3.0, 4.0], "nucleus_dapi_std": [1.0, 1.0, 2.0, 2.0]})
    matrix = cc._matrix(cells, ["nucleus_dapi_mean", "nucleus_dapi_std"])
    assert matrix.shape == (4, 2) and np.isfinite(matrix).all()


def test_training_refuses_an_unknown_input_mode_and_a_missing_microtubule_channel():
    cells = pd.DataFrame({"well": ["A1"], "site": [1]})
    with pytest.raises(ValueError, match="input_mode must be 'DNA' or 'DNA\\+MT'"):
        cc.train_cell_cycle_model(cells, ["interphase"], input_mode="MT")
    with pytest.raises(ValueError, match="needs the microtubule channel"):
        cc.train_cell_cycle_model(cells, ["interphase"], input_mode="DNA+MT")


@pytest.mark.parametrize("baseline,enrichment,alpha,power", [
    (float("nan"), 3.0, 0.05, 0.8), (1.5, 3.0, 0.05, 0.8), (0.1, 1.0, 0.05, 0.8),
    (0.1, 3.0, 0.7, 0.8), (0.1, 3.0, 0.05, 0.4)])
def test_the_arrest_power_calculation_refuses_impossible_rates(baseline, enrichment, alpha, power):
    with pytest.raises(ValueError, match="S5 needs a baseline"):
        cc._s5_power(baseline, enrichment=enrichment, alpha=alpha, power=power)


def test_the_arrest_power_needs_more_cells_for_a_smaller_enrichment_and_infinite_for_none_possible():
    small = cc._s5_power(0.05, enrichment=2.0)["required_cells"]
    large = cc._s5_power(0.05, enrichment=4.0)["required_cells"]
    assert small > large > 0
    assert cc._s5_power(1.0)["required_cells"] == float("inf")


def test_the_settings_are_checked_and_the_arrest_genes_are_listed():
    ok = {"ops_cell_cycle": "DNA", "nucleus_channel": "dapi"}
    options = cc._options(ok)
    assert options["family"] == "tabular" and options["arrest"] == cc.ARREST_GENES and options["dna"] == "dapi"
    listed = cc._options({**ok, "ops_cell_cycle_arrest_genes": "KIF11, ,PLK1", "ops_cell_cycle_seed": 4})
    assert listed["arrest"] == ["KIF11", "PLK1"] and listed["seed"] == 4
    for settings, message in [
            ({"ops_cell_cycle": None}, "ops_cell_cycle must be None"),
            ({**ok, "ops_cell_cycle_model_family": "svm"}, "ops_cell_cycle_model_family must be one of"),
            ({**ok, "ops_cell_cycle_tabular": "forest"}, "ops_cell_cycle_tabular must be one of"),
            ({**ok, "ops_cell_cycle_finetune": "all"}, "ops_cell_cycle_finetune must be one of"),
            ({"ops_cell_cycle": "DNA+MT"}, "needs ops_cell_cycle_mt_channel")]:
        with pytest.raises(ValueError, match=message):
            cc._options(settings)
    assert cc._options({"ops_cell_cycle": "DNA+MT", "ops_cell_cycle_mt_channel": "tub"})["mt"] == "tub"


def test_labels_are_read_with_the_last_label_of_each_cell_and_refused_when_wrong(tmp_path):
    good = pd.DataFrame({"plate": [1, 1, 1], "well": ["A1", "A1", "A2"], "site": [1, 1, 1],
                         "label": [3, 3, 5], "stage": ["interphase", "metaphase", "artefact"]})
    path = tmp_path / "labels.csv"
    good.to_csv(path, index=False)
    labels = cc.read_cell_cycle_labels(str(path))
    assert len(labels) == 2 and labels["plate"].tolist() == ["1", "1"]
    assert labels.loc[labels["well"] == "A1", "stage"].iloc[0] == "metaphase"
    good.drop(columns="stage").to_csv(path, index=False)
    with pytest.raises(ValueError, match="lack"):
        cc.read_cell_cycle_labels(str(path))
    good.assign(stage="late").to_csv(path, index=False)
    with pytest.raises(ValueError, match="must be one of"):
        cc.read_cell_cycle_labels(str(path))


def _checks(**passed):
    """A checks table with one row per named check; ``value`` may be given as ``S6=(passed, value)``."""
    rows = []
    for name, entry in passed.items():
        verdict, value = entry if isinstance(entry, tuple) else (entry, float("nan"))
        rows.append({"check": name, "passed": verdict, "value": value})
    return pd.DataFrame(rows)


def test_each_failed_check_collapses_the_stages_it_judges():
    assert cc.failed_stages(_checks(S1=False)) == ["metaphase", "prometaphase"]
    assert cc.failed_stages(_checks(S5=False)) == ["metaphase", "prometaphase"]
    assert cc.failed_stages(_checks(S2=False)) == ["ana_telo_cyto", "telophase_daughters"]
    assert "g2_prophase" in cc.failed_stages(_checks(S3=False))
    assert "mitotic" in cc.failed_stages(_checks(S1=False, S4=False))
    assert cc.failed_stages(_checks(S6=(False, 0.95))) == ["S/G2"]
    assert cc.failed_stages(_checks(S6=(False, 0.2))) == ["G1", "G2", "S"]
    assert cc.failed_stages(_checks(S6b=False)) == ["G1", "G2", "S"]
    assert cc.failed_stages(_checks(S1=None, S6=(None, float("nan")))) == []
