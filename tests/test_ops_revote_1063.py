"""Item 1063: a finished well called again from its stored field caches (``ops_decode_revote``).

On the four sequencing fields of the published well A1 full tier, a decode that
stores its field caches is run, then a revote of the same well from those
caches under the same settings. Every genotype table both write -- the
``ops_barcodes`` rows, ``calls_A1.parquet``, ``field_stats_A1.csv`` and the
FDR report -- must have the same content, with ``ops_ring_owner`` off and
on. Opt-in, as the decode tests of ``test_ops_e2e_testdata.py``
(``SPACR_OPS_E2E_FULL=1``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from tests.test_ops_e2e_testdata import PLATE, WELL, _run, _settings, _table

pytestmark = [pytest.mark.network, pytest.mark.integration,
              pytest.mark.usefixtures("replay_old_settings")]

def _tables(db: Path):
    """The content hash of every genotype table a decode writes for the well."""
    folder = db.parent / "results" / "ops_decode"
    out = {"ops_barcodes": hashlib.sha256(
        _table(db, "ops_barcodes").sort_values("object_id").to_csv(index=False).encode()
    ).hexdigest()}
    out["calls"] = hashlib.sha256(pd.read_parquet(folder / f"calls_{WELL}.parquet")
                                  .to_csv(index=False).encode()).hexdigest()
    out["field_stats"] = hashlib.sha256((folder / f"field_stats_{WELL}.csv").read_bytes()
                                        ).hexdigest()
    fdr = json.loads((folder / f"decode_fdr_{WELL}.json").read_text())
    out["fdr"] = hashlib.sha256(json.dumps(fdr, sort_keys=True).encode()).hexdigest()
    return out


@pytest.mark.parametrize("ring", [False, True], ids=["ring_off", "ring_on"])
def test_a_revote_from_the_field_caches_writes_the_tables_of_a_decode(
        ops_e2e_full, tmp_path, ring):
    from spacr.ops_engine import _replace_well_rows

    root = ops_e2e_full
    settings = _settings(root, tmp_path)
    settings.update({"n_workers": 1, "ops_store_field_cache": True, "ops_footprint": 3.0,
                     "ops_ring_owner": ring,
                     "ops_sbs_cell_method": "watershed" if ring else "off"})
    db = Path(_run(settings, ["stitch"])["db"])
    objects = pd.read_parquet(root / "reference" / "objects" / "ops_objects.parquet")
    _replace_well_rows(str(db), "ops_objects", objects, PLATE, WELL)
    decoded = _run(settings, ["decode"])["wells"][WELL]["decode"]
    assert "revote" not in decoded and decoded["objects_assigned"] > 10_000
    if ring:
        assert decoded["decode_rules"]["ring"]["margin"] == 2.0
        stats = pd.read_csv(db.parent / "results" / "ops_decode" / f"field_stats_{WELL}.csv")
        assert stats["ring_admitted"].sum() > 0
    before = _tables(db)
    from spacr.ops_field_cache import cache_source

    cache = Path(cache_source(str(db.parent / WELL / "decode_cache")))
    assert cache == db.parent / "decode_cache.zarr" / WELL

    def _stamps():
        return {str(p.relative_to(cache)): p.stat().st_mtime_ns for p in cache.rglob("*")}

    stamps = _stamps()
    assert any(n.startswith("site") for n in stamps)
    revoted = _run({**settings, "ops_decode_revote": True}, ["decode"])["wells"][WELL]
    assert _tables(db) == before
    stamp = revoted["decode"]["revote"]
    assert stamp["revote"] is True and stamp["source_cache"] == str(cache)
    assert stamp["fields_cached"] == 4 and len(stamp["settings_digest"]) == 64
    assert _stamps() == stamps
    report = json.loads((db.parent / WELL / "ops_report.json").read_text())
    assert report["decode"]["revote"]["revote"] is True
    assert report["decode"]["revote"]["source_cache"] == str(cache)
