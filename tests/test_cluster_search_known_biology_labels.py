"""spacr.cluster_search: known biology from label columns, and the HDBSCAN method.

``KnownBiology.from_labels`` is the ParaScape form of the known biology: label
columns over all genes become groups (a binary label keeps its rarer value, a
multi-class label every value with enough development genes), pairs are
re-indexed to the scored rows, and the folds and the held-out split follow
the rows. ``_hdbscan`` clusters the row-normalised profiles, and still runs on
a scikit-learn whose HDBSCAN has no ``copy`` argument.
"""
from __future__ import annotations

import numpy as np
import pytest

from spacr import cluster_search as CS


def _labels_case():
    """Ten genes, the last two not scored; a binary and a multi-class label."""
    dev = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 1], bool)
    fin = ~dev
    binary = np.array(["no", "no", "yes", "no", "yes", "no", "yes", "no", None, "no"], object)
    multi = np.array(["a", "a", "b", "b", "a", "c", "a", "b", "c", None], object)
    pairs = {"string": np.array([[0, 1], [2, 6], [4, 5]])}
    folds = [(dev & (np.arange(10) % 2 == 0), dev & (np.arange(10) % 2 == 1))]
    return dev, fin, {"bin": (binary, "binary"), "multi": (multi, "multi")}, pairs, folds


def test_from_labels_builds_groups_pairs_and_folds_over_the_scored_rows():
    dev, fin, labels, pairs, folds = _labels_case()
    rows = np.arange(8)
    known = CS.KnownBiology.from_labels(labels, pairs, dev, fin, folds, rows=rows, min_dev=2)
    assert known.n == 8
    np.testing.assert_array_equal(known.train, dev[:8])
    np.testing.assert_array_equal(known.evaluate, fin[:8])
    P, pair_dev = known.pairs["string"]
    assert P.tolist() == [[0, 1], [2, 6], [4, 5]]
    assert pair_dev.tolist() == [True, False, True]
    assert [m.tolist() for m, _flag in known.groups["bin"]] == [[2, 4, 6]]
    multi = {tuple(m.tolist()) for m, _flag in known.groups["multi"]}
    assert multi == {(0, 1, 4, 6), (2, 3, 7)}
    assert {tuple(m.tolist()) for m, _flag in known.f1_labels["multi"]} == {(0, 1, 4, 6), (2, 3, 7), (5,)}
    assert known.min_group == 2 and known.f1_min_train == 1 and known.f1_min_eval == 1
    assert len(known.folds) == 1 and known.folds[0][0].shape == (8,)
    np.testing.assert_array_equal(known.heldout_split[1], fin[:8])
    assert known.pair_sources == ["string"]


def test_from_labels_leaves_out_a_binary_label_larger_than_max_binary():
    dev, fin, labels, pairs, folds = _labels_case()
    known = CS.KnownBiology.from_labels(labels, pairs, dev, fin, folds, min_dev=2, max_binary=2)
    assert "bin" not in known.groups
    assert [m.tolist() for m, _flag in known.f1_labels["bin"]] == [[2, 4, 6]]
    assert known.n == 10


def test_hdbscan_finds_two_directions_and_runs_without_the_copy_argument(monkeypatch):
    pytest.importorskip("sklearn.cluster", reason="HDBSCAN comes with scikit-learn")
    from sklearn import cluster

    rng = np.random.default_rng(0)
    X = np.vstack([np.array([5.0, 0.0, 0.0]) + rng.normal(scale=0.05, size=(20, 3)),
                   np.array([0.0, 5.0, 0.0]) + rng.normal(scale=0.05, size=(20, 3))])
    labels = CS._hdbscan(X, 5)
    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1 and labels[0] != labels[20]
    real = cluster.HDBSCAN
    seen = []

    def no_copy(**kwargs):
        """An HDBSCAN that refuses ``copy``, as older scikit-learn does."""
        if "copy" in kwargs:
            raise TypeError("unexpected keyword argument 'copy'")
        seen.append(kwargs)
        return real(copy=True, **kwargs)

    monkeypatch.setattr(cluster, "HDBSCAN", no_copy)
    again = CS._hdbscan(X, (5, 3))
    assert seen == [{"min_cluster_size": 5, "min_samples": 3}]
    assert len(set(again[:20])) == 1 and again[0] != again[20]
