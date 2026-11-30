"""``spacr migrate <project>``: move an old-format project to fov.ome.zarr and the store (item 1073).

Exit codes: 0 done (or a dry run); 1 an error, a failed field or a check that did not pass;
2 blocked (several plates, a well that is not letter + number, nothing to migrate).
``spacr store migrate <db>`` stays as the tables-only path.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def build_parser() -> argparse.ArgumentParser:
    """The ``spacr migrate`` parser."""
    from .qt.i18n import tr

    p = argparse.ArgumentParser(prog="spacr migrate", description=tr(
        "Migrate an old-format project in place to fov.ome.zarr and the spaCR store."))
    p.add_argument("project", help=tr("the project folder"))
    p.add_argument("--dry-run", action="store_true", help=tr("report only; change nothing"))
    p.add_argument("--json", action="store_true", help=tr("print the report as JSON"))
    only = p.add_mutually_exclusive_group()
    only.add_argument("--images-only", action="store_true", help=tr("skip the tables"))
    only.add_argument("--tables-only", action="store_true", help=tr("skip the images"))
    p.add_argument("--delete-originals", action="store_true",
                   help=tr("delete each original image after its stored plane is verified"))
    p.add_argument("--delete-legacy", action="store_true",
                   help=tr("remove legacy_npy/ after a full verify"))
    p.add_argument("--ngff-version", choices=("0.6", "0.5"), default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """Run ``spacr migrate``; see the module docstring for the exit codes."""
    import contextlib

    from . import project_migrate

    args = build_parser().parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = project_migrate.migrate_project(
                args.project, dry_run=args.dry_run, images=not args.tables_only,
                tables=not args.images_only, delete_originals=args.delete_originals,
                delete_legacy=args.delete_legacy, ngff_version=args.ngff_version,
                printer=lambda text: print(text, file=sys.stderr))
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        else:
            print(f"migrate FAILED: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, default=str))
    else:
        print(project_migrate.format_report(report))
    if report["status"] == "blocked":
        return 2
    return 1 if report["status"] == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
