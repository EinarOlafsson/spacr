"""Item 1191a: the coverage-debt section of the floor exemptions only shrinks.

The maintainer chose on 2026-12-08 to hold the 34 modules below the 90% floor
at their level instead of failing the gate.  The list below is that day's
section; a module may leave it, never join it.
"""
from __future__ import annotations

from pathlib import Path

EXEMPTIONS = Path(__file__).resolve().parents[1] / "tools" / "coverage_floor_exemptions.txt"
MARK = "coverage debt held at its 2026-12-08 level (item 1191"

HELD_2026_12_08 = frozenset({
    "spacr/_mask_batches.py",
    "spacr/_mask_tracing.py",
    "spacr/annotation_audit.py",
    "spacr/cli_migrate.py",
    "spacr/cli_run.py",
    "spacr/cli_store.py",
    "spacr/cluster_search.py",
    "spacr/measurement_store.py",
    "spacr/ome_zarr_convert.py",
    "spacr/ops_auto_genotype.py",
    "spacr/ops_cell_cycle.py",
    "spacr/ops_cluster_search.py",
    "spacr/ops_cycles.py",
    "spacr/ops_decode_qc_panels.py",
    "spacr/ops_feature_info.py",
    "spacr/ops_live.py",
    "spacr/ops_stitch.py",
    "spacr/project_migrate.py",
    "spacr/qt/job_queue.py",
    "spacr/qt/point_annotator.py",
    "spacr/qt/screens/batch.py",
    "spacr/qt/voyager3_panel.py",
    "spacr/qt/widgets/ops_live_preview.py",
    "spacr/run_dashboard/config.py",
    "spacr/run_dashboard/figures.py",
    "spacr/run_dashboard/manager.py",
    "spacr/run_dashboard/netif.py",
    "spacr/run_dashboard/server.py",
    "spacr/run_dashboard/service.py",
    "spacr/run_dashboard/session.py",
    "spacr/run_dashboard/tls.py",
    "spacr/run_dashboard/tunnel.py",
    "spacr/stitch_core.py",
    "spacr/store_browse.py",
})


def _debt_lines():
    """The modules the exemptions file lists as 2026-12-08 coverage debt."""
    text = EXEMPTIONS.read_text(encoding="utf-8").splitlines()
    return {line.split(":", 1)[0].strip() for line in text
            if not line.startswith("#") and MARK in line}


def test_no_module_joins_the_debt_section():
    added = _debt_lines() - HELD_2026_12_08
    assert not added, f"modules may leave the 2026-12-08 coverage debt, not join it: {sorted(added)}"


def test_the_debt_section_is_not_empty_by_accident():
    assert _debt_lines(), "the 2026-12-08 coverage debt section is missing from the exemptions file"
