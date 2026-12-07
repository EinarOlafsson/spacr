"""Build well relocation records from the markers of the older well mover (item 1187d).

    python tools/backfill_relocation_records.py RUN ROOT [--apply]

RUN is the OPS run folder the wells were moved out of, ROOT the folder they
were moved to, which holds the ``.plateA_move_verified_<plate>_<well>``
markers. Without ``--apply`` the tool only prints what it would write; with
it, it writes ``RUN/<well>.relocated.json`` for each well move of RUN's
plate (``spacr.well_relocation.backfill_records``). A well that already has
a different record is reported as a conflict and left alone. Unknown
arguments are refused.
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    """Run the backfill; returns the exit code (1 when any marker is a conflict)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="the OPS run folder the wells were moved out of")
    parser.add_argument("root", help="the folder they were moved to (holding the markers)")
    parser.add_argument("--apply", action="store_true", help="write the records (default: dry run)")
    args = parser.parse_args(argv)

    from spacr.well_relocation import backfill_records, record_path

    try:
        found = backfill_records(args.run, args.root, apply=args.apply)
    except ValueError as error:
        print(f"backfill: {error}", file=sys.stderr)
        return 2
    for entry in found:
        if entry["action"] in ("write", "written"):
            verb = "would write" if entry["action"] == "write" else "wrote"
            print(f"{verb} {record_path(args.run, entry['well'])}: "
                  f"{json.dumps(entry['record'], sort_keys=True)}")
        else:
            print(f"{entry['action']} {entry['marker']}: {entry['reason'] or 'already recorded'}")
    if not found:
        print(f"backfill: no move markers in {args.root}")
    return 1 if any(e["action"] == "conflict" for e in found) else 0


if __name__ == "__main__":
    sys.exit(main())
