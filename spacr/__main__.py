"""Command-line entry point for ``python -m spacr``.

The module builds and dispatches spaCR's command-line subcommands. Every
window command opens the PySide6 application; with no subcommand it opens on
the Home tab.

Copyright © 2025 olafsson lab
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Return the argparse parser exposing the ``spacr`` CLI subcommands.

    :returns: Parser accepting a single positional ``command`` argument.
    """
    parser = argparse.ArgumentParser(prog="spacr")
    parser.add_argument(
        "command",
        nargs="?",
        default="gui",
        choices=[
            "gui",
            "mask",
            "measure",
            "classify",
            "annotate",
            "sequencing",
            "umap",
            "make-masks",
            "version",
            "audit-annotations",
        ],
        help="Command to run.",
    )
    return parser


#: The subcommand a user types -> the Qt tab it should open on.
#:
#: `gui` names no tab: it opens on Home, which is what it always did.
_APP_KEYS = {
    "mask": "mask",
    "measure": "measure",
    "classify": "classify_merged",
    "annotate": "annotate",
    "sequencing": "map_barcodes",
    "umap": "umap",
    "make-masks": "make_masks",
}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; dispatch to the requested spacr subcommand.

    :param argv: Argument list to parse. When None, ``sys.argv[1:]`` is used.
    :returns: ``0`` for the version command; window commands return the Qt
        launcher's integer exit status.
    :raises SystemExit: with code ``2`` when argparse rejects the arguments or
        a command accepted by the parser has no dispatcher. ``parser.error``
        never returns, so there is no exit code to hand back in either case.
    """
    import sys

    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["audit-annotations"]:
        from .annotation_audit import main as audit_main

        return int(audit_main(arguments[1:]))

    if arguments[:1] == ["check-raw"]:
        from .raw_integrity import check_raw_main

        return int(check_raw_main(arguments[1:]))

    if arguments[:1] == ["check-store"]:
        from .store import check_store_main

        return int(check_store_main(arguments[1:]))

    if arguments[:1] == ["store-diff"]:
        from .store import store_diff_main

        return int(store_diff_main(arguments[1:]))

    if arguments[:2] == ["convert", "sbs-to-zarr"]:
        from .ops_engine import sbs_to_zarr_main

        return int(sbs_to_zarr_main(arguments[2:]))

    if arguments[:1] == ["crops"]:
        from .crops import crops_main

        return int(crops_main(arguments[1:]))

    if arguments[:1] == ["relocate-record"]:
        from .well_relocation import relocate_record_main

        return int(relocate_record_main(arguments[1:]))

    if arguments[:1] == ["run"]:
        from .cli_run import main as run_main

        return int(run_main(arguments[1:]))

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        from .version import version_str
        print(version_str)
        return 0

    if args.command in ("gui", "mask", "measure", "classify", "annotate",
                        "sequencing", "umap", "make-masks"):
        from .qt import run

        key = _APP_KEYS.get(args.command)
        return int(run([key] if key else []) or 0)

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
