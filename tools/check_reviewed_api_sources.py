#!/usr/bin/env python3
"""Name every reviewed API translation whose English source has been rewritten.

WHY THIS EXISTS. A reviewed record is pinned to the exact English block it was
reviewed against. Change that docstring and the record no longer describes any
sentence in the code, so ``build_documentation_i18n.py --assemble`` refuses it
and the docs build fails -- on the FIRST stale record of the FIRST language it
reads, long after the branch has landed. The build is also minutes of work, so
it is a slow way to learn that one docstring edit broke nine locales.

This reads the same records the builder reads, applies the same four tests it
applies (block index in range, source text, source hash, target-neutral
context) and names every record that fails, over every language, in seconds.
Run it on a branch before it lands, after any docstring change.

A retired record is skipped, as the builder skips it: it is evidence about a
sentence that no longer exists, kept with its reviewer and its reason, and not
compared against anything. A record for a symbol outside the documentation
subset is skipped for the same reason the builder skips it.

Exit status is 0 when nothing is stale and 1 when something is, so a landing
chain can gate on it.

A stale record is NOT repaired here. There are two honest repairs and both are
the author's call: keep the reviewed sentence word for word and put the new
wording in a paragraph of its own after it, which leaves every locale valid; or
retire the record in the translation repository and move the pin, which keeps
the review and accepts English for that block. Rewriting the translation to
match new English would claim a review nobody gave.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_documentation_i18n as builder  # noqa: E402  (path first)


def _records(path: Path):
    """Every record of one reviewed file, or none when it cannot be read."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"unreadable reviewed file: {path} ({exc})"
    records = document.get("records") if isinstance(document, dict) else None
    if not isinstance(records, list):
        return None, f"reviewed file holds no record list: {path}"
    return records, ""


def stale_records(languages=None, docs=None):
    """``(path, label, what)`` for every live record that no longer applies.

    ``what`` is the builder's own word for the failure: ``index``, ``source``,
    ``hash`` or ``context``.

    :param languages: language folders to read; all of them when None.
    :param docs: the public docstrings; read from the source tree when None.
    :returns: the failures, in path then label order.
    """
    docs = builder.public_docstrings() if docs is None else docs
    failures = []
    folders = sorted(p for p in builder.REVIEWED_API_DIR.iterdir() if p.is_dir())
    if languages:
        wanted = {str(language) for language in languages}
        folders = [folder for folder in folders if folder.name in wanted]
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            records, complaint = _records(path)
            if records is None:
                failures.append((str(path.relative_to(ROOT)), "", complaint))
                continue
            for record in records:
                if not isinstance(record, dict) or record.get("retired"):
                    continue
                label = str(record.get("label", ""))
                symbol, separator, raw_index = label.rpartition("#")
                if not separator or symbol not in docs:
                    continue
                try:
                    index = int(raw_index)
                except ValueError:
                    failures.append((str(path.relative_to(ROOT)), label, "index"))
                    continue
                blocks, _layout = builder.translatable_blocks(docs[symbol])
                if not 0 <= index < len(blocks):
                    failures.append((str(path.relative_to(ROOT)), label, "index"))
                    continue
                source = str(record.get("source", ""))
                if blocks[index] != source:
                    failures.append((str(path.relative_to(ROOT)), label, "source"))
                elif record.get("source_sha256") != builder._source_hash(source):
                    failures.append((str(path.relative_to(ROOT)), label, "hash"))
                elif builder._api_translation_source(source) != str(record.get("context", "")):
                    failures.append((str(path.relative_to(ROOT)), label, "context"))
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--languages", nargs="*", default=None,
                        help="language folders to read; all of them by default.")
    parser.add_argument("--quiet", action="store_true",
                        help="print the count only, not each record.")
    arguments = parser.parse_args(argv)
    failures = stale_records(arguments.languages)
    if not arguments.quiet:
        for path, label, what in failures:
            print(f"{what}: {label or '(file)'}: {path}")
    if not failures:
        print("reviewed API translations: every live record still applies")
        return 0
    symbols = sorted({label.rpartition("#")[0] for _p, label, _w in failures if label})
    print(f"reviewed API translations: {len(failures)} stale record(s) over "
          f"{len(symbols)} symbol(s): {', '.join(symbols)}")
    print("Keep each reviewed sentence word for word and add new wording in a "
          "paragraph after it, or retire the records in the translation "
          "repository; see docs/i18n/TRANSLATION_INPUTS.md.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
