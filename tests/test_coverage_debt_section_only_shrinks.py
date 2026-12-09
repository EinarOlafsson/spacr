"""Item 1191a: the coverage-debt section of the floor exemptions only shrinks.

The maintainer chose on 2026-12-08 to hold the 34 modules below the 90% floor
at their level instead of failing the gate.  The list below is that day's
section; a module may leave it, never join it.  It is now empty (item 1191 done).
"""
from __future__ import annotations

from pathlib import Path

EXEMPTIONS = Path(__file__).resolve().parents[1] / "tools" / "coverage_floor_exemptions.txt"
MARK = "coverage debt held at its 2026-12-08 level (item 1191"

HELD_2026_12_08 = frozenset()


def _debt_lines():
    """The modules the exemptions file lists as 2026-12-08 coverage debt."""
    text = EXEMPTIONS.read_text(encoding="utf-8").splitlines()
    return {line.split(":", 1)[0].strip() for line in text
            if not line.startswith("#") and MARK in line}


def test_no_module_joins_the_debt_section():
    added = _debt_lines() - HELD_2026_12_08
    assert not added, f"modules may leave the 2026-12-08 coverage debt, not join it: {sorted(added)}"


def test_an_empty_debt_section_is_the_finished_state():
    """Item 1191 is done when no module is listed; the section's heading stays as the record."""
    text = EXEMPTIONS.read_text(encoding="utf-8")
    assert "COVERAGE DEBT HELD AT THE 2026-12-08 LEVEL (item 1191" in text, (
        "the 2026-12-08 coverage debt heading is missing from the exemptions file")
    assert _debt_lines() <= HELD_2026_12_08, "the debt section may be empty, never larger"
