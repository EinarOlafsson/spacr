#!/usr/bin/env python3
"""Pack a finished v2 example project into a tutorial example zip, after a privacy and layout check.

The project must be what a spaCR command wrote: this tool never edits a store, a settings file or a log.
It refuses the project when any of the following is true, and writes nothing:

* a file holds a private string (the ``--forbid`` list: user names, home or mount paths, host names);
* a file belongs to the old layout (``*.npy``, ``*.npz``, ``measurements.db``, ``merged/``, ``results/``);
* a path is a link or leaves the project.

The zip is deterministic: members sorted by path, fixed time stamp, stored mode 0644. A ``manifest.json`` with
the SHA-256 and size of every member and a ``README.txt`` are added as the first two members.

Usage::

    python tools/tutorials/package_example_zip.py PROJECT_DIR OUT_ZIP --readme README.txt \\
        --forbid carruthers --forbid olafsson --forbid /media/ --forbid /home/carruthers
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

STAMP = (2026, 1, 1, 0, 0, 0)
OLD_LAYOUT_SUFFIXES = ('.npy', '.npz')
OLD_LAYOUT_NAMES = ('measurements.db',)
OLD_LAYOUT_FOLDERS = ('merged', 'results', 'stack', 'masks')
SKIP_NAMES = ('.DS_Store',)


def members(project: Path):
    """Every file of the project, as ``(relative posix path, absolute path)``, sorted; empty folders are left out."""
    root = project.resolve()
    rows = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'{path} is a link; example zips hold plain files only')
        if not path.is_file() or path.name in SKIP_NAMES:
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'{path} leaves the project')
        rows.append((path.relative_to(root).as_posix(), path))
    return rows


def layout_problems(rows):
    """The members that belong to the old project layout."""
    bad = []
    for name, _ in rows:
        parts = name.split('/')
        if (name.endswith(OLD_LAYOUT_SUFFIXES) or parts[-1] in OLD_LAYOUT_NAMES
                or parts[0] in OLD_LAYOUT_FOLDERS):
            bad.append(name)
    return bad


def private_hits(rows, forbidden):
    """``(member, forbidden string)`` for every member whose bytes or name hold a forbidden string."""
    needles = [(text, text.encode()) for text in forbidden]
    hits = []
    for name, path in rows:
        data = path.read_bytes()
        for text, raw in needles:
            if raw in data or text in name:
                hits.append((name, text))
    return hits


def pack(project: Path, out: Path, readme: Path, forbidden, top: str):
    """Write ``out``; the members sit under the folder ``top``."""
    rows = members(project)
    bad = layout_problems(rows)
    if bad:
        raise SystemExit(f'old-layout files in the project: {bad[:10]}')
    hits = private_hits(rows, forbidden)
    readme_text = readme.read_text(encoding='utf-8')
    for text in forbidden:
        if text in readme_text:
            hits.append(('README.txt', text))
    if hits:
        raise SystemExit(f'private strings found, nothing written: {hits[:20]}')
    manifest = {
        'layout': 'v2',
        'files': {name: {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'bytes': path.stat().st_size} for name, path in rows},
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        def add(arcname, data):
            info = zipfile.ZipInfo(f'{top}/{arcname}', STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
        add('README.txt', readme_text.encode('utf-8'))
        add('manifest.json', manifest_bytes)
        for name, path in rows:
            add(name, path.read_bytes())
    return len(rows) + 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('project', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--readme', type=Path, required=True)
    parser.add_argument('--forbid', action='append', default=[],
                        help='a string that must not occur in any member (repeatable)')
    parser.add_argument('--top', default=None, help='folder inside the zip; default: the project folder name')
    args = parser.parse_args(argv)
    count = pack(args.project, args.out, args.readme, args.forbid, args.top or args.project.name)
    print(f'{args.out}: {count} members')
    return 0


if __name__ == '__main__':
    sys.exit(main())
