"""Item 1127: the array vote gives the calls and counts of the loop vote, bit for bit.

``vote_matched_arrays`` is the vectorised form of ``vote_matched_reads``; the remaining
vote copies of the spacer-prefix decode (the weighted counts, the FDR sweep, the grid
search) run on it. Every test compares it with the loop on seeded synthetic frames:
ties, zero weights, decoys, the minority rule, collisions of one barcode in several
objects, neighbour bleed and every ranking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import ops_prefix as P
from spacr.ops_sbs import (ARRAY_VOTE_MIN_READS, group_matched_reads, vote_matched_arrays,
                           vote_matched_reads)

NAMES = [f"G{i:02d}" for i in range(12)] + ["DECOY1", "DECOY2"]


def _frame(rng, n_objects, n_reads, *, ties=False, dtype=np.float64, raw=False):
    """A random matched-read frame."""
    objects = rng.integers(1, n_objects + 1, n_reads) * 3
    pool = 2 if ties else len(NAMES)
    targets = np.array(NAMES)[rng.integers(0, pool, n_reads)]
    if ties:
        # one object per few reads so equal counts are common
        objects = rng.integers(1, n_objects + 1, n_reads)
    distances = rng.choice([0, 0, 1, 2], n_reads)
    quality = (rng.integers(0, 5, n_reads) / 4.0 if ties else rng.random(n_reads) * 1.3 - 0.1)
    quality = quality.astype(dtype)
    frame = {"objects": objects, "targets": targets, "distances": distances, "quality": quality,
             "gaps": rng.random(n_reads) * 30.0 - 2.0, "strength": rng.random(n_reads) * 500.0}
    if raw:
        frame["raw"] = [t + "ACGT"[int(r)] for t, r in zip(targets, rng.integers(0, 3, n_reads))]
    return frame


def _neighbours(rng, n_objects, ties):
    ids = [(i * 1 if ties else i * 3) for i in range(1, n_objects + 1)]
    out = {}
    for a in ids:
        for b in rng.choice(ids, 2):
            if a != int(b):
                out.setdefault(a, set()).add(int(b))
                out.setdefault(int(b), set()).add(a)
    return out


OPTIONS = [
    {},
    {"min_fraction": 0.0, "single_read_quality": 0.0},
    {"min_fraction": 1.0, "single_read_quality": 0.0},
    {"min_fraction": 0.5, "single_read_quality": 0.2},
    {"min_fraction": 0.0, "single_read_quality": 0.0, "minority_min_reads": 3},
    {"min_fraction": 0.0, "single_read_quality": 0.0, "min_support": 2},
    {"quality_weighted": True, "min_fraction": 0.6},
    {"quality_weighted": True, "min_fraction": 0.0, "single_read_quality": 0.0,
     "distance_weight": "decay", "decay_px": 8.0, "interior_px": 1.0},
    {"quality_weighted": True, "min_fraction": 0.4, "distance_weight": "distance_only",
     "decay_px": 3.0, "min_weight": 0.0},
    {"distance_weight": "decay", "decay_px": 2.0, "min_weight": 0.0, "min_fraction": 0.0,
     "single_read_quality": 0.0},
    {"min_fraction": 0.0, "single_read_quality": 0.0, "neighbour_discount": 0.5,
     "quality_weighted": True},
    {"min_fraction": 0.0, "single_read_quality": 0.0, "neighbour_discount": 0.5,
     "drop_neighbour_bleed": True, "minority_min_reads": 2},
    {"rank_by": "quality", "min_fraction": 0.0, "single_read_quality": 0.0},
    {"rank_by": "strength", "min_fraction": 0.3, "single_read_quality": 0.1},
]


def _loop(frame, options, neighbours):
    return vote_matched_reads(
        frame["objects"], frame["targets"], frame["distances"], frame["quality"],
        gaps=frame["gaps"], strength=frame["strength"], raw=frame.get("raw"),
        neighbours=neighbours, array=False, **options)


def _array(frame, options, neighbours):
    return vote_matched_arrays(
        frame["objects"], frame["targets"], frame["distances"], frame["quality"],
        gaps=frame["gaps"], strength=frame["strength"], raw=frame.get("raw"),
        neighbours=neighbours, **options).calls()


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_array_vote_equals_the_loop_on_random_frames(ties, dtype):
    rng = np.random.default_rng(1127 + 7 * ties)
    checked = called = 0
    for trial in range(60):
        n_objects = int(rng.integers(1, 40))
        frame = _frame(rng, n_objects, int(rng.integers(1, 400)), ties=ties, dtype=dtype,
                       raw=bool(trial % 2))
        neighbours = _neighbours(rng, n_objects, ties)
        for options in OPTIONS:
            want = _loop(frame, options, neighbours)
            got = _array(frame, options, neighbours)
            assert got == want, (trial, options)
            checked += 1
            called += len(want)
    assert checked and called


def test_array_vote_handles_big_groups_for_the_mean_quality_ranking():
    rng = np.random.default_rng(5)
    frame = _frame(rng, 3, 3000)
    options = {"rank_by": "quality", "min_fraction": 0.0, "single_read_quality": 0.0}
    assert _array(frame, options, None) == _loop(frame, options, None)


def test_ties_zero_weights_and_empty_frames():
    frame = {"objects": [1, 1, 2, 2, 3], "targets": ["A", "B", "A", "A", "A"],
             "distances": [0, 0, 0, 1, 0], "quality": [0.5, 0.5, 0.5, 0.5, 0.0],
             "gaps": [0.0, 0.0, 0.0, 0.0, 0.0], "strength": [1.0, 1.0, 1.0, 1.0, 1.0]}
    for options in ({}, {"min_fraction": 0.0, "single_read_quality": 0.0},
                    {"min_fraction": 0.0, "single_read_quality": 0.0, "quality_weighted": True}):
        got, want = _array(frame, options, None), _loop(frame, options, None)
        assert got == want
    tied = vote_matched_arrays(**{k: frame[k] for k in ("objects", "targets", "distances", "quality")},
                               min_fraction=0.0, single_read_quality=0.0).calls()
    assert 1 not in tied and tied[2]["guide"] == "A" and tied[2]["n_corrected"] == 1
    empty = vote_matched_arrays([], [], [], [])
    assert empty.calls() == {} and vote_matched_reads([], [], [], [], array=True) == {}


def test_the_dispatch_votes_by_array_from_the_size_limit_and_never_with_evidence():
    rng = np.random.default_rng(3)
    frame = _frame(rng, 50, ARRAY_VOTE_MIN_READS + 10)
    args = (frame["objects"], frame["targets"], frame["distances"], frame["quality"])
    auto = vote_matched_reads(*args, min_fraction=0.0, single_read_quality=0.0)
    loop = vote_matched_reads(*args, min_fraction=0.0, single_read_quality=0.0, array=False)
    assert auto == loop
    evidence = {}
    assert vote_matched_reads(*args, min_fraction=0.0, single_read_quality=0.0,
                              evidence=evidence) == loop and evidence["votes"]
    with pytest.raises(ValueError):
        vote_matched_reads(*args, array=True, evidence={})
    with pytest.raises(ValueError):
        vote_matched_arrays(*args, rank_by="strength")


def test_one_grouping_serves_many_weight_settings():
    rng = np.random.default_rng(11)
    frame = _frame(rng, 30, 500)
    groups = group_matched_reads(frame["objects"], frame["targets"], frame["distances"])
    for decay in (0.0, 4.0, 9.0):
        options = ({"distance_weight": "decay", "decay_px": decay} if decay else {})
        options.update(min_fraction=0.0, single_read_quality=0.0, quality_weighted=True)
        got = vote_matched_arrays(frame["objects"], frame["targets"], frame["distances"],
                                  frame["quality"], gaps=frame["gaps"], groups=groups,
                                  **options).calls()
        assert got == _loop(frame, options, None)


def test_the_counting_paths_of_the_prefix_decode_equal_the_loop():
    rng = np.random.default_rng(21)
    n = 900
    reads = pd.DataFrame({"cell": rng.integers(1, 80, n), "status": "exact",
                          "prefix": np.array(NAMES)[rng.integers(0, 6, n)],
                          "distance": rng.choice([0, 1], n), "quality": rng.random(n)})
    reads["gene"] = np.where(reads["prefix"].str.startswith("DECOY"), P.DECOY_GENE, "geneX")
    for method in ("recipe_simple", "spacr"):
        for minority in (0, 3):
            counts = P._called_counts(reads, method, minority_min_reads=minority)
            rule = P._vote_rule(method, minority_min_reads=minority)
            from spacr.ops_decode import vote_field
            primary, _short, _t = vote_field(reads["cell"].tolist(), reads["prefix"].tolist(),
                                             reads["distance"].tolist(), reads["quality"].tolist(),
                                             rule, evidence={})
            decoy = sum(reads.set_index("prefix")["gene"].to_dict()[h["guide"]] == P.DECOY_GENE
                        for h in primary.values())
            assert counts == (len(primary) - decoy, decoy)
