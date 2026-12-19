"""Every module writes a project only into the six v2 folders.

Maintainer rule (layout v2): a project holds only images/, measurements/,
settings/, logs/, reports/ and cache/, and cache/ is gone after a successful
run. OPS writes v2 fully; its run is checked end to end in
test_project_layout_v2_ops.py (six folders, cache/ removed, store sealed).

The classic modules (mask, measure, crops and the others) still write v1
folders at the project root. Each such root folder name is listed per source
file in layout_v1_root_gaps.json, the known v1 gaps. This test fails when a
file joins a NEW top-level name onto a project root that is neither one of
the six folders nor a listed gap, and when a listed gap is gone from the
source (so the list only shrinks). 1.6.0.2 ships when the list is empty.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAPS = Path(__file__).with_name("layout_v1_root_gaps.json")
SIX = {"images", "measurements", "settings", "logs", "reports", "cache"}
JOIN = re.compile(
    r"os\.path\.join\(\s*(?:settings\[['\"](?:src|dst)['\"]\](?:\[0\])?|src|dst|source|"
    r"root|project_dir|project|destination)\s*,\s*['\"]([A-Za-z0-9_.]+)['\"]")


#: Files whose roots are not projects: the installer and GPU governor (program
#: folders), and the store modules (their root is measurements/ itself).
NOT_PROJECTS = {
    "spacr/install_cleanup.py": "installer program folders",
    "spacr/_gpu_governor.py": "Windows system folder",
    "spacr/store.py": "root is the store folder measurements/",
    "spacr/store_seal.py": "root is the store folder measurements/",
    "spacr/measurement_store.py": "root is the store folder measurements/",
}


def scan():
    found = {}
    for path in sorted((ROOT / "spacr").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("spacr/qt/") or rel in NOT_PROJECTS:
            continue
        names = sorted({m for m in JOIN.findall(path.read_text(encoding="utf-8"))
                        if m not in SIX})
        if names:
            found[rel] = names
    return found


def test_no_module_adds_a_new_root_folder_outside_the_six():
    listed = json.loads(GAPS.read_text(encoding="utf-8"))
    new = {f: sorted(set(n) - set(listed.get(f, ()))) for f, n in scan().items()}
    new = {f: n for f, n in new.items() if n}
    assert not new, ("new top-level names joined onto a project root; write them "
                     f"under one of {sorted(SIX)} (project_layout helpers): {new}")


def test_the_gap_list_only_shrinks():
    listed = json.loads(GAPS.read_text(encoding="utf-8"))
    found = scan()
    stale = {f: sorted(set(n) - set(found.get(f, ()))) for f, n in listed.items()}
    stale = {f: n for f, n in stale.items() if n}
    assert not stale, f"routed gaps still listed; remove them from {GAPS.name}: {stale}"
