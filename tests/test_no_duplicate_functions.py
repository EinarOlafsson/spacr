"""No new copy of a function or class may enter spacr/ (D1, one implementation).

``tools/find_duplicates.py --fast`` groups every function and class of at
least five statements whose normalised AST is identical (exact) or whose
token shingles overlap by at least 0.8 (near). Every cluster that exists
today is listed in ``tools/duplicate_allowlist.txt``, one per line. A cluster
passes when all its members sit on one allowlist line, so removing a copy
never fails, and adding one always does: a new member joins a cluster no
line covers.

When this fails, call the existing implementation instead of copying it. If
the two really must differ, make them differ enough not to match, or, for a
maintainer-approved exception, add the cluster to the allowlist with
``python tools/find_duplicates.py --fast``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "tools" / "duplicate_allowlist.txt"


def _finder():
    spec = importlib.util.spec_from_file_location("find_duplicates", ROOT / "tools" / "find_duplicates.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _allowed():
    groups = []
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            groups.append({member.strip() for member in line.split("|")})
    return groups


def test_no_new_duplicate_function_or_class_in_spacr():
    clusters = _finder().ast_clusters(str(ROOT / "spacr"))
    allowed = _allowed()
    new = [cluster for cluster in clusters
           if not any(set(cluster) <= group for group in allowed)]
    assert not new, (
        "new duplicate functions or classes (call the existing one instead):\n"
        + "\n".join(" | ".join(cluster) for cluster in new))


def test_the_allowlist_names_whole_clusters():
    for group in _allowed():
        assert len(group) >= 2, group
        assert all(":" in member for member in group), group
