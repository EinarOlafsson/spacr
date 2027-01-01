#!/usr/bin/env python
"""Refuse a release that has no written summary of its changes.

Every GitHub release carries the hand-written notes in
``docs/notes/release_notes_<version>.md``: a plain-language account of what
changed since the previous version, in the sections the earlier releases use.
1.5.1.7 was published with only GitHub's generated "Full Changelog" link
because the workflow fell back to ``--generate-notes``; the maintainer then
made written notes a rule for every release (2026-11-05). ``release.yml``
runs this before anything is built and publishes the file as the release body.

    python tools/require_release_notes.py 1.5.1.8
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "docs" / "notes"
MIN_CHARS = 600
#: GitHub refuses a release body over 125,000 characters, and it does so after
#: PyPI has published. ``release.yml`` may put a sentence before the notes.
MAX_CHARS = 124_000
CHANGE_SECTIONS = ("## Compatibility notes", "## New features", "## Improvements",
                   "## Performance improvements", "## Bug fixes")
#: Every section of a release text, in the order of NumPy's and pandas' release
#: notes (maintainer, 2027-01-01). A section without entries is left out.
SECTIONS = ("## Highlights", "## Compatibility notes", "## Deprecations",
            "## Expired deprecations", "## New features", "## Improvements",
            "## Performance improvements", "## Bug fixes", "## Known issues",
            "## Installation")
#: Releases before 1.6.0.0 keep the sections they were published with.
OLDER_SECTIONS = ("### New", "### Improved", "### Fixed")
#: Wordings of the earlier release texts.
OLD_WORDINGS = ("Fixed a problem where", "### Required actions", "### Check first")


def notes_path(version: str, notes_dir: Path = NOTES_DIR) -> Path:
    """Return where the notes for ``version`` live."""
    return notes_dir / f"release_notes_{version}.md"


def form_problems(version: str, text: str) -> list:
    """List where ``text`` leaves the form of the release notes.

    :param version: the version the notes are for.
    :param text: the release text.
    :returns: one sentence per problem; empty when the form is kept.
    """
    found = []
    lines = text.splitlines()
    if not lines or lines[0].rstrip() != f"# spaCR {version} Release Notes":
        found.append(f"the first line is not '# spaCR {version} Release Notes'")
    if not re.search(r"^Released on \d{4}-\d{2}-\d{2}\.$", text, re.M):
        found.append("the line 'Released on YYYY-MM-DD.' is missing")
    if not re.search(r"^This release supports Python versions \d+\.\d+-\d+\.\d+\.$", text, re.M):
        found.append("the line 'This release supports Python versions X-Y.' is missing")
    used = [line.rstrip() for line in lines if line.startswith("## ")]
    unknown = [section for section in used if section not in SECTIONS]
    if unknown:
        found.append("unknown sections: " + ", ".join(unknown))
    elif used != [section for section in SECTIONS if section in used]:
        found.append("the sections are not in the order " + ", ".join(SECTIONS))
    if not any(section in used for section in CHANGE_SECTIONS):
        found.append("the notes have none of: " + ", ".join(CHANGE_SECTIONS))
    if f'"spacr=={version}"' not in text:
        found.append(f"the installation section does not name spacr=={version}")
    found += [f"'{wording}' is a wording of the earlier notes"
              for wording in OLD_WORDINGS if wording in text]
    return found


def problems(version: str, notes_dir: Path = NOTES_DIR) -> list:
    """List what keeps the notes for ``version`` from being publishable."""
    path = notes_path(version, notes_dir)
    if not path.is_file():
        return [f"{path.relative_to(notes_dir.parent.parent)} does not exist"]
    text = path.read_text(encoding="utf-8")
    found = []
    if tuple(int(part) for part in re.findall(r"\d+", version)) < (1, 6):
        if not re.search(rf"^## spaCR {re.escape(version)}\s*$", text, re.M):
            found.append(f"the notes do not start a '## spaCR {version}' section")
        if not any(section in text for section in OLDER_SECTIONS):
            found.append("the notes have none of: " + ", ".join(OLDER_SECTIONS))
    else:
        found += form_problems(version, text)
    if len(text.strip()) < MIN_CHARS:
        found.append(f"the notes are {len(text.strip())} characters; "
                     f"a summary of the changes needs at least {MIN_CHARS}")
    if len(text) > MAX_CHARS:
        found.append(f"the notes are {len(text)} characters; GitHub takes a release "
                     f"text of at most 125000. Keep a summary of up to {MAX_CHARS} and "
                     f"link the rest")
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version")
    arguments = parser.parse_args(argv)
    found = problems(arguments.version)
    for problem in found:
        print(f"::error::Release notes for {arguments.version}: {problem}",
              file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
