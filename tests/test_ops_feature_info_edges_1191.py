"""Item 1191: the feature screen on small, odd and badly labelled tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import ops_feature_info as ofi
from tests.test_ops_feature_info_964 import _data


def test_the_arithmetic_follows_the_device_name():
    """'cpu' and 'torch:cpu' both run on the CPU, and 'auto' picks the GPU only when present."""
    assert ofi._math_for("cpu").name == "cpu"
    pytest.importorskip("torch")
    assert ofi._math_for("torch:cpu").name == "cpu"
    assert ofi._math_for(None).name in {"cpu", "cuda"}
    assert ofi._math_for("auto").name in {"cpu", "cuda"}


def test_a_conditional_without_conditioning_columns_is_the_block_itself():
    """No given columns means nothing to subtract."""
    xp = ofi._math_for("cpu")
    matrix = np.array([[2.0, 0.5, 0.1], [0.5, 1.5, 0.2], [0.1, 0.2, 1.0]])
    block = ofi._conditional(xp.asarray(matrix), xp, [0, 1], [], 1e-9)
    assert np.allclose(xp.numpy(block), matrix[:2, :2])
    given = ofi._conditional(xp.asarray(matrix), xp, [0, 1], [2], 1e-9)
    assert given[0, 0] < matrix[0, 0]
    total, within = xp.asarray(matrix), xp.asarray(matrix * 0.5 + np.eye(3) * 0.5)
    bits, _t, unique = ofi._column_bits(total, within, xp, [0, 1], [], 1e-9)
    assert bits.shape == (2,) and (unique >= 0).all()


def test_size_matched_partners_cope_with_short_tails_and_clashes():
    """A one-row tail bin is merged away and no row is paired with its own gene."""
    rng = np.random.default_rng(0)
    sizes = np.arange(21, dtype=float)
    owner = np.arange(21) % 3
    partner = ofi._size_matched_partners(sizes, owner, rng, width=10)
    assert sorted(partner.tolist()) == list(range(21))
    assert (owner[partner] != owner).sum() > 0
    assert ofi._size_matched_partners(np.array([1.0]), np.array([0]), rng).tolist() == [0]
    lone = ofi._size_matched_partners(np.arange(5.0), np.zeros(5, int), rng, width=2)
    assert len(lone) == 5


def _small(**over):
    """A small old and new table pair with every label column."""
    old, new, _ = _data(genes=20, per=30)
    return old, new


def test_the_screen_finds_its_identity_columns_and_refuses_empty_new_tables():
    """Shared plate, well, site and label columns are the default identity; no numbers is an error."""
    old, new = _small()
    new = new.drop(columns=["cell"])
    for frame in (old, new):
        frame["plate"] = "p"
    old["label"], new["label"] = np.arange(len(old)), np.arange(len(old))
    out = ofi.screen(old.drop(columns=["gene"]).assign(gene=old["gene"]), new,
                     label="gene", id_columns=None, permutations=2, device="cpu")
    assert out["summary"]["cells"] > 0
    with pytest.raises(ValueError, match="no numeric feature columns"):
        ofi.screen(old, new[["plate", "label"]], label="gene", permutations=1, device="cpu")


def test_labels_can_come_from_a_separate_cells_table():
    """Gene, guide and well columns may live in a third table keyed by the identity."""
    old, new = _small()
    cells = old[["cell", "gene", "sgRNA", "well", "site"]]
    old = old.drop(columns=["gene", "sgRNA", "well", "site"])
    out = ofi.screen(old, new, cells, id_columns=["cell"], permutations=2, device="cpu")
    assert out["summary"]["genes"] == 20
    with pytest.raises(ValueError, match="no 'gene' column"):
        ofi.screen(old, new, id_columns=["cell"], permutations=1, device="cpu")


def test_a_permutation_unit_must_be_known_and_available():
    """Guides need their column, fields work, and anything else is refused."""
    old, new = _small()
    out = ofi.screen(old, new, id_columns=["cell"], permutations=2, perm_unit="field",
                     device="cpu")
    assert out["summary"]["perm_unit"] == "field"
    with pytest.raises(ValueError, match="needs the 'sgRNA' column"):
        ofi.screen(old.drop(columns=["sgRNA"]), new, id_columns=["cell"], permutations=1,
                   device="cpu")
    with pytest.raises(ValueError, match="must be 'guide', 'field' or 'cell'"):
        ofi.screen(old, new, id_columns=["cell"], perm_unit="plate", device="cpu")


def test_a_table_without_guides_or_permutations_still_reports():
    """No guide column and no permutations leave the guide check empty and the null at zero."""
    old, new = _small()
    out = ofi.screen(old.drop(columns=["sgRNA"]), new, id_columns=["cell"], permutations=0,
                     perm_unit="cell", device="cpu")
    assert np.isnan(out["table"]["guide_bits"]).all()
    assert (out["table"]["null_mean"] == 0).all()
    one_well = old.assign(well=0, site=0)
    out = ofi.screen(one_well, new, id_columns=["cell"], permutations=0, device="cpu")
    assert (out["table"]["heldout_bits"] == 0).all()
    guided = ofi.screen(old, new, id_columns=["cell"], permutations=0, device="cpu")
    assert np.isfinite(guided["table"]["guide_bits"]).any()


def test_a_screen_whose_genes_have_one_guide_has_no_guide_check():
    """With a single guide per gene no cell can be predicted from the other guides."""
    old, new = _small()
    old["sgRNA"] = old["gene"]
    out = ofi.screen(old, new, id_columns=["cell"], permutations=2, device="cpu")
    assert np.isnan(out["table"]["guide_bits"]).all()


def test_the_network_check_reports_the_added_nats():
    """The small network learns gene from old, then from old and new features."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    gene = np.repeat(np.arange(4), 30)
    values = rng.normal(size=(120, 4)) + gene[:, None] * 0.5
    fold = (np.arange(120) % 2).astype(np.int64)
    out = ofi._mlp_check(values, 2, gene, fold, seed=0, epochs=2)
    assert set(out) == {"old", "old_new", "added_nats"}
    assert out["added_nats"] == pytest.approx(out["old"] - out["old_new"])
    old, new = _small()
    screened = ofi.screen(old, new, id_columns=["cell"], permutations=1, device="cpu",
                          mlp=True)
    assert "added_nats" in screened["mlp"]


def test_families_can_be_a_mapping():
    """A mapping of family to columns is used as given, as lists."""
    assert ofi._families({"f": ("a", "b")}) == {"f": ["a", "b"]}
