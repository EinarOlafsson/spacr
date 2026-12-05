"""Item 1152: the ring owner rule is off by default; on stays an option.

The sweep arm without ring ownership won on every error measure, so a read
beyond the core footprint is no longer given to its nearest nucleus unless
``ops_ring_owner`` is set. Every other ring setting is unchanged.
"""
from __future__ import annotations

import numpy as np

from spacr import ops_decode, ops_sbs
from spacr.ops_settings import OPS_DEFAULTS
from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION

LIBRARY = ["ACGTAC", "TGCATG", "CATGCA"]
A, B, C = LIBRARY
BASE = {"ops_assign_by_cell_territory": True, "ops_footprint": 3.0,
        "ops_decode_runner_up": True, "ops_read_neighbour_discount": 1.0}

#: (id0, id1, gap0, gap1, barcode, cell label at the read): nucleus 1 has no
#: core read, only two ring reads (5 px beyond its boundary) inside its cell.
ROWS = [(1, -1, 5.0, 9.0, A, 1)] * 2


def _evidence():
    n = len(ROWS)
    values = np.full((n, 6, 4), 10.0, np.float32)
    for i, row in enumerate(ROWS):
        for c, base in enumerate(row[4]):
            values[i, c, ops_sbs.BASES.index(base)] = 1000.0
    peaks = np.array([[4, 4 + 2 * i] for i in range(n)], np.int32)
    cells = np.zeros((64, 64), np.int32)
    for (y, x), row in zip(peaks, ROWS):
        cells[y, x] = row[5]
    return {"strength": np.full(n, 500.0, np.float32), "values": values, "peaks": peaks,
            "gap": np.array([[r[2], r[3]] for r in ROWS], np.float32),
            "id0": np.array([r[0] for r in ROWS]), "id1": np.array([r[1] for r in ROWS]),
            "owned0": np.ones(n, bool), "owned_ids": np.array([1]),
            "owned_areas": np.full(1, 80.0), "cycles": np.arange(1, 7),
            "cell_labels": cells}


def _called(**settings):
    rule = ops_decode.decode_rule(ops_decode.resolve_settings({**BASE, **settings}))
    matcher, decoys = ops_decode.matcher_for(LIBRARY, ())
    out = ops_decode.field_calls(_evidence(), rule, LIBRARY, matcher, decoys, threshold=100.0,
                                 footprint=3.0, max_distance=0, min_fraction=0.6,
                                 single_read_quality=0.0, crosstalk="none",
                                 evidence_rows=True)
    return {o: h["guide"] for o, h in out["calls"].items()}


def test_the_default_is_off_and_the_old_on_is_recorded():
    assert OPS_DEFAULTS["ops_ring_owner"] is False
    assert OPS_DEFAULTS["ops_ring_margin_px"] == 2.0
    assert DEFAULT_CHANGES[1152] == {"ops_ring_owner": True}
    assert SETTINGS_SCHEMA_VERSION >= 1152
    assert ops_decode.ring_owner_rule({}) is None


def test_default_assigns_no_read_beyond_the_core_footprint():
    assert _called() == {}


def test_the_same_reads_are_admitted_with_the_owner_on():
    assert _called(ops_ring_owner=True) == {1: A}
