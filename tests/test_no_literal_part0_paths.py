"""No code in ``spacr/`` or ``tools/`` may name a store part file literally.

Store table parts are renumbered (after a backfill, plate A parts become
``part-1``), so a literal ``part-0.parquet`` path is wrong sooner or later.
Read store tables through ``spacr.store``; take part paths from its file
registry. The fix for a failure is to replace the literal path with the reader.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"part-0\.parquet|[\"'/]part-0[\"'/]")
SKIP = {"__pycache__", ".git", "node_modules"}


def _offenders():
    found = []
    for folder in ("spacr", "tools"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            if SKIP & set(path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                if PATTERN.search(line):
                    found.append(f"{path.relative_to(ROOT)}:{number}")
    return found


def test_no_literal_part0_store_path_in_spacr_or_tools():
    offenders = _offenders()
    assert not offenders, "literal part-0 store paths:\n  " + "\n  ".join(
        offenders[:20])
