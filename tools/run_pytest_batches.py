#!/usr/bin/env python3
"""Run a pytest suite in bounded file batches.

Long-lived pytest workers retain imported scientific libraries, fitted models,
and plotting state.  Splitting the file list across fresh pytest processes
keeps that accumulated resident memory below the hosted-runner limit while
preserving the same marker selection and test coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

NO_TESTS_COLLECTED = 5

#: Repository root; file shards are keyed by the path relative to it, exactly
#: as ``tests/conftest.py`` keys them.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Files per serial collection pass that pre-selects non-Qt-directory files.
PRESELECT_CHUNK = 64

#: Files per process when ``--collect-selected-files`` collects the whole
#: suite. One serial pass over all ~5,800 files took 32-33 minutes on a hosted
#: runner and crossed the 45-minute ``--batch-timeout`` on three nightly runs
#: (2026-12-03), so each chunk gets its own process and its own timeout.
COLLECT_CHUNK = 500


#: Exit status reported for a batch killed by ``--batch-timeout``
#: (the same number GNU ``timeout`` uses).
BATCH_TIMED_OUT = 124


def _run_bounded(command, *, env=None, timeout: float = 0):
    """Run ``command``; past ``timeout`` seconds kill its whole process group.

    A per-test timeout only sees a test's own phases. Run 37245630937 lost
    hours to time spent OUTSIDE any test -- a pytest-xdist controller moving
    a one-megabyte test id, a pool join in teardown -- so the batch as a
    whole also needs a ceiling. The process group matters: killing only the
    pytest controller would orphan its xdist workers.
    """
    if not timeout or timeout <= 0:
        kwargs = {"check": False}
        if env is not None:
            kwargs["env"] = env
        return subprocess.run(command, **kwargs)
    import signal as _signal

    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(
            f"::error title=Batch timed out::killed after {timeout:g} s: "
            + " ".join(str(part) for part in command),
            flush=True,
        )
        for sig, grace in ((_signal.SIGTERM, 15), (_signal.SIGKILL, 30)):
            try:
                os.killpg(process.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                process.wait(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                continue
        return subprocess.CompletedProcess(command, BATCH_TIMED_OUT)
    return subprocess.CompletedProcess(command, process.returncode)


def _test_files(paths: Sequence[str]) -> list[str]:
    """Return the sorted, de-duplicated test files below ``paths``."""
    found: set[Path] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            found.add(path)
        elif path.is_dir():
            found.update(path.rglob("test_*.py"))
        else:
            raise FileNotFoundError(f"test path does not exist: {path}")
    return [str(path) for path in sorted(found, key=lambda item: str(item))]


def file_shard(path, count: int) -> int:
    """Return the zero-based CI file shard of one test module path.

    The same function as ``_ci_file_shard`` in ``tests/conftest.py``, which
    drops every other shard's items after collection. Applying it here, before
    batching, keeps a shard from importing and deselecting the other five
    sixths of the suite: Qt shard 4 of run 41462717049 started 310 batches for
    its 783 files, and 115 of them collected nothing.
    """
    test_path = Path(str(path))
    try:
        label = test_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        label = test_path.as_posix()
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(count)


def _environment_file_shard() -> tuple[int, int]:
    """Read ``(index, count)`` from the variables ``tests/conftest.py`` reads."""
    count = int(os.environ.get("SPACR_PYTEST_FILE_SHARD_COUNT", "1"))
    index = int(os.environ.get("SPACR_PYTEST_FILE_SHARD_INDEX", "0"))
    if count < 1 or index < 0 or index >= count:
        raise ValueError(
            "SPACR_PYTEST_FILE_SHARD_INDEX must be within "
            f"[0, {count}); got {index}"
        )
    return index, count


def _batches(items: Sequence[str], size: int) -> list[list[str]]:
    """Split ``items`` into non-empty lists of at most ``size`` entries."""
    if size < 1:
        raise ValueError("batch size must be at least 1")
    return [list(items[start:start + size])
            for start in range(0, len(items), size)]


def _timeout_plugin_available() -> bool:
    """Whether ``pytest-timeout`` is importable in this interpreter.

    Checked rather than assumed: ``--timeout`` is that plugin's option and
    pytest rejects an unknown one before collecting anything, so passing it
    blind turns a missing diagnostic into a job that runs no tests at all.
    """
    try:
        return importlib.util.find_spec("pytest_timeout") is not None
    except (ImportError, ValueError):
        return False


def _qt_batches_are_excluded(marker: str) -> bool:
    """Accept only a conjunction that explicitly excludes the Qt marker."""
    terms = [term.strip() for term in marker.split(" and ")]
    return "not qt" in terms and all(
        re.fullmatch(r"not [A-Za-z_][A-Za-z_0-9]*", term)
        for term in terms
    )


def _only_automatically_qt_files(batch: Sequence[str]) -> bool:
    """Recognize a batch whose files all get the repository's Qt marker."""
    root = Path.cwd().resolve()
    for raw_path in batch:
        try:
            relative = Path(raw_path).resolve().relative_to(root)
        except ValueError:
            return False
        if relative.parts[:2] != ("tests", "qt"):
            return False
    return bool(batch)


def _qt_batches_are_required(marker: str) -> bool:
    """Accept a positive Qt conjunction without alternative selections."""
    terms = [term.strip() for term in marker.split(" and ")]
    return "qt" in terms and all(
        term == "qt" or (term != "not qt" and
                         re.fullmatch(r"not [A-Za-z_][A-Za-z_0-9]*", term))
        for term in terms
    )


def _contains_automatically_qt_files(batch: Sequence[str]) -> bool:
    """Whether a batch contains files that need no Qt selection preflight."""
    return any(_only_automatically_qt_files([path]) for path in batch)


def pytest_collection_finish(session):
    """Return the final marker-selected files to the optional collection pass."""
    output = os.environ.get("SPACR_PYTEST_SELECTED_FILES")
    if output:
        paths = sorted({str(item.path.resolve()) for item in session.items})
        Path(output).write_text(json.dumps(paths), encoding="utf-8")


#: Markers ``tests/conftest.py`` gives a test from its file's PATH, so a
#: file's text cannot rule them out (``_automatic_ci_markers``).
PATH_MARKERS = frozenset({"qt", "integration"})

_MARKER_TOKEN = re.compile(r"\s*(\(|\)|[A-Za-z_][A-Za-z_0-9]*)")


def _marker_prefilter(marker: str):
    """The test a file's text must pass to hold a test ``marker`` selects, or None.

    Only for an expression whose ``not`` applies to single names: then
    every positively named marker counts as present when its name occurs
    as a word in the file, every negated one as absent, and the
    expression evaluated that way is True for every file that can hold a
    selected test (a test only carries the markers its source names; the
    path markers in :data:`PATH_MARKERS` are not text, so an expression
    naming one positively gets no prefilter).

    :returns: a ``callable(text) -> bool``, or None when no sound prefilter
        exists for ``marker``.
    """
    tokens, position = [], 0
    while position < len(marker.rstrip()):
        match = _MARKER_TOKEN.match(marker, position)
        if match is None:
            return None
        tokens.append(match.group(1))
        position = match.end()
    positive, negative = set(), set()
    for index, token in enumerate(tokens):
        if token in ("and", "or", "not", "(", ")"):
            if token == "not" and index + 1 < len(tokens) and tokens[index + 1] in ("(", "not"):
                return None
            continue
        (negative if index and tokens[index - 1] == "not" else positive).add(token)
    if not positive or positive & negative or positive & PATH_MARKERS:
        return None
    words = {name: re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE) for name in positive}

    def could_select(text: str) -> bool:
        """Evaluate ``marker`` with the markers ``text`` names, negations assumed absent."""
        present = {name: bool(words[name].search(text)) for name in positive}
        return _evaluate_marker(tokens, present)

    try:
        could_select("")
    except (IndexError, ValueError):
        return None
    return could_select


def _evaluate_marker(tokens, present) -> bool:
    """Evaluate pytest's ``-m`` grammar (or / and / not / parentheses) over ``present``."""
    position = 0

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def peek():
        return tokens[position] if position < len(tokens) else None

    def either():
        value = both()
        while peek() == "or":
            take()
            value = both() or value
        return value

    def both():
        value = negation()
        while peek() == "and":
            take()
            value = negation() and value
        return value

    def negation():
        token = take()
        if token == "not":
            return not negation()
        if token == "(":
            value = either()
            if take() != ")":
                raise ValueError("unbalanced parentheses")
            return value
        if token in ("and", "or", ")"):
            raise ValueError(f"unexpected {token!r}")
        return present.get(token, False)

    value = either()
    if position != len(tokens):
        raise ValueError("trailing tokens")
    return value


def _files_that_can_select(files, marker):
    """Drop the files whose text names no marker ``marker`` needs (cired11).

    The Slow job collected all ~5,900 test files to find the ~110 slow or
    heavy tests: 12 serial chunks of 500 files at 5-7 minutes each, 76 of its
    90 minutes on run 47718281195. A file that never names ``slow`` or
    ``heavy`` cannot hold a test that carries either, so it is not imported
    at all; the files left are still collected for real, so a file that
    names the word in prose costs one import and nothing else. A file that
    cannot be read is kept.

    :returns: ``files`` in input order, filtered when :func:`_marker_prefilter`
        has a test for ``marker``; otherwise unchanged.
    """
    could_select = _marker_prefilter(marker)
    if could_select is None:
        return list(files)
    kept = []
    for path in files:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            kept.append(path)
            continue
        if could_select(text):
            kept.append(path)
    print(f"pytest selection: {len(kept)} of {len(files)} files name a marker "
          f"'{marker}' needs; collecting those", flush=True)
    return kept


def _collect_selected_files(files, marker, *, timeout=0, faulthandler_timeout=0):
    """Collect in separate serial processes of at most ``COLLECT_CHUNK`` files.

    Each process gets the whole ``timeout``, so a slow runner can no longer
    push one suite-wide collection past it, and a real hang names its chunk.

    :returns: ``(status, selected files in sorted order)``; the first failing
        chunk's status stops the collection.
    """
    selected: list = []
    chunks = range(0, len(files), COLLECT_CHUNK)
    for number, start in enumerate(chunks, start=1):
        chunk = files[start:start + COLLECT_CHUNK]
        if len(chunks) > 1:
            print(f"pytest selection: collecting chunk {number}/{len(chunks)} "
                  f"({len(chunk)} files)", flush=True)
        status, found = _collect_selected_chunk(
            chunk, marker, timeout=timeout,
            faulthandler_timeout=faulthandler_timeout)
        if status:
            return status, []
        selected.extend(found)
    return 0, sorted(set(selected))


def _collect_selected_chunk(files, marker, *, timeout=0, faulthandler_timeout=0):
    """Collect one chunk in a separate serial process."""
    with tempfile.TemporaryDirectory(prefix="spacr-pytest-selection-") as directory:
        output = Path(directory) / "files.json"
        env = dict(os.environ)
        env["SPACR_PYTEST_SELECTED_FILES"] = str(output)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (
            str(Path(__file__).resolve().parent.parent), env.get("PYTHONPATH"),
        )))
        env.pop("SPACR_TEST_COUNT_DIR", None)
        command = [sys.executable, "-m", "pytest", *files, "-m", marker,
                   "--collect-only", "-q", "-n", "0", "--tb=short",
                   "-p", "tools.run_pytest_batches"]
        if faulthandler_timeout > 0:
            command.extend(["-o", f"faulthandler_timeout={faulthandler_timeout}"])
        result = _run_bounded(command, env=env, timeout=timeout)
        if result.returncode not in (0, NO_TESTS_COLLECTED):
            return result.returncode, []
        selected = json.loads(output.read_text(encoding="utf-8"))
        allowed = {str(Path(path).resolve()): path for path in files}
        if not isinstance(selected, list) or any(path not in allowed for path in selected):
            raise ValueError("pytest selected files outside the requested inputs")
        return 0, [allowed[path] for path in sorted(set(selected))]


def _preselect_nonqt_files(files, marker, *, timeout=0, faulthandler_timeout=0):
    """Drop files outside ``tests/qt`` whose collection selects no test.

    Most modules outside ``tests/qt`` have no Qt test, so a batch made only
    of them used to cost one serial collection each (about 20 s on a hosted
    runner) to learn that. One collection per ``PRESELECT_CHUNK`` files
    learns it for all of them. Files under ``tests/qt`` always carry the Qt
    marker and are kept without collecting. A chunk whose collection fails
    keeps all of its files, so the per-batch collection still runs them and
    reports the failure against its batch.

    :returns: ``(kept files in input order, files known to select a test)``.
    """
    candidates = [path for path in files if not _only_automatically_qt_files([path])]
    dropped: set[str] = set()
    confirmed: set[str] = set()
    for start in range(0, len(candidates), PRESELECT_CHUNK):
        chunk = candidates[start:start + PRESELECT_CHUNK]
        status, selected = _collect_selected_files(
            chunk, marker, timeout=timeout,
            faulthandler_timeout=faulthandler_timeout,
        )
        if status:
            print(f"pytest preselection: collection of {len(chunk)} files "
                  f"exited {status}; keeping them for per-batch collection",
                  flush=True)
            continue
        confirmed.update(selected)
        dropped.update(set(chunk) - set(selected))
    kept = [path for path in files if path not in dropped]
    print(f"pytest preselection: {len(candidates) - len(dropped)} of "
          f"{len(candidates)} files outside tests/qt select a test", flush=True)
    return kept, confirmed


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="*", default=["tests"],
        help="Test files or directories (default: tests).",
    )
    parser.add_argument(
        "--marker", required=True,
        help="Pytest marker expression applied to every batch.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Maximum files per fresh pytest process (default: 32).",
    )
    parser.add_argument(
        "--workers", type=int, default=2,
        help="xdist workers within each batch (default: 2).",
    )
    parser.add_argument(
        "--ignore", action="append", default=[], metavar="PATH",
        help="Exclude a file or directory before batching; repeat as needed.",
    )
    parser.add_argument(
        "--faulthandler-timeout", type=int, default=0, metavar="SECONDS",
        help="Pytest faulthandler timeout; 0 retains pytest's configured value.",
    )
    parser.add_argument(
        "--per-test-timeout", type=int, default=0, metavar="SECONDS",
        help=(
            "Kill any single test that runs longer than SECONDS and report "
            "it by name (default: 0, no ceiling). Needs pytest-timeout."
        ),
    )
    parser.add_argument(
        "--batch-timeout", type=float, default=0, metavar="SECONDS",
        help=(
            "Kill a whole batch (controller and workers) that runs longer "
            f"than SECONDS and report exit {BATCH_TIMED_OUT} (default: 0, "
            "no ceiling)."
        ),
    )
    parser.add_argument(
        "--collect-selected-files", action="store_true",
        help="collect the marker-selected files once before forming fresh batches",
    )
    parser.add_argument(
        "--skip-qt-only-batches", action="store_true",
        help="skip global batches containing only automatically Qt-marked "
        "files when --marker is a conjunction excluding qt",
    )
    parser.add_argument(
        "--precollect-nonqt-batches", action="store_true",
        help="use serial pytest collection to avoid starting workers for empty "
        "Qt selections outside tests/qt; requires a positive Qt conjunction",
    )
    parser.add_argument(
        "--select-file-shard", action="store_true",
        help="keep only the files of the shard named by "
        "SPACR_PYTEST_FILE_SHARD_INDEX/COUNT before forming batches; "
        "--skip-qt-only-batches implies it, because tests/conftest.py drops "
        "the files of the other shards anyway",
    )
    parser.add_argument(
        "--preselect-nonqt-files", action="store_true",
        help="with --precollect-nonqt-batches, collect files outside tests/qt "
        "in chunks once and drop those that select no test before batching",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run EVERY selected batch and return the first failing exit status.

    EVERY, and that word is the whole of this function's contract. It used
    to return the moment a batch failed, which reads as a reasonable
    economy and is not: the batches partition the suite, so stopping at
    the first failure means the batches after it never run at all.

    Measured on one commit: this stopped at batch 19 of 54, so thirty-five
    batches -- about two thirds of the partition -- were never executed,
    and the job reported "one failure". A file in batch 39 had three real
    failures that had gone unreported for days, because no run ever
    reached it. A CI job that describes a PREFIX of the suite while
    looking like a verdict on all of it is worse than one that is simply
    slow.
    """
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("workers must be at least 1")
    if args.skip_qt_only_batches and not _qt_batches_are_excluded(args.marker):
        raise ValueError(
            "--skip-qt-only-batches requires a conjunction of negative "
            "markers including 'not qt'"
        )
    if args.precollect_nonqt_batches and not _qt_batches_are_required(args.marker):
        raise ValueError(
            "--precollect-nonqt-batches requires a positive Qt conjunction"
        )

    ignored = [Path(path).resolve() for path in args.ignore]
    files = [path for path in _test_files(args.paths)
             if not any(Path(path).resolve() == excluded
                        or excluded in Path(path).resolve().parents
                        for excluded in ignored)]
    if not files:
        raise FileNotFoundError("no test_*.py files found")
    if args.batch_size < 1:
        raise ValueError("batch size must be at least 1")
    if args.preselect_nonqt_files and not args.precollect_nonqt_batches:
        raise ValueError(
            "--preselect-nonqt-files requires --precollect-nonqt-batches"
        )
    if args.select_file_shard or args.skip_qt_only_batches:
        index, count = _environment_file_shard()
        total = len(files)
        files = [path for path in files if file_shard(path, count) == index]
        print(f"file shard {index} of {count}: {len(files)} of {total} files",
              flush=True)
        if not files:
            print("file shard holds no files; no batches started", flush=True)
            return 0
    confirmed: set[str] = set()
    if args.preselect_nonqt_files:
        files, confirmed = _preselect_nonqt_files(
            files, args.marker, timeout=args.batch_timeout,
            faulthandler_timeout=args.faulthandler_timeout,
        )
    if args.collect_selected_files:
        files = _files_that_can_select(files, args.marker)
        status, files = _collect_selected_files(
            files, args.marker, timeout=args.batch_timeout,
            faulthandler_timeout=args.faulthandler_timeout,
        )
        if status:
            return status
        if not files:
            print("pytest collection selected no files; no batches started", flush=True)
            return 0
    batches = _batches(files, args.batch_size)

    failed: list = []
    for number, batch in enumerate(batches, start=1):
        if args.skip_qt_only_batches and _only_automatically_qt_files(batch):
            print(
                f"pytest batch {number}/{len(batches)}: {len(batch)} files; "
                "all automatically qt-marked and excluded by --marker",
                flush=True,
            )
            continue
        print(
            f"pytest batch {number}/{len(batches)}: {len(batch)} files",
            flush=True,
        )
        command = [
            sys.executable, "-m", "pytest", *batch,
            "-m", args.marker,
        ]
        if args.workers > 1:
            command.extend([
                "-n", str(args.workers), "--dist", "loadfile",
            ])
        elif args.collect_selected_files:
            command.extend(["-n", "0"])
        if args.per_test_timeout > 0 and not _timeout_plugin_available():
            # SAY IT ONCE, LOUDLY, AND STILL RUN. `--timeout` is pytest-timeout's
            # option, not pytest's, so passing it without the plugin makes
            # pytest exit with "unrecognized arguments" -- EVERY batch, before
            # a single test runs. A ceiling is a diagnostic; the suite is the
            # job. Failing the whole run because the diagnostic is unavailable
            # would be a worse trade than losing the diagnostic.
            #
            # It is not declared in setup.py, pyproject.toml or any
            # requirements file: `_pytest-suite.yml` pip-installs it for the Qt
            # suite and nothing installs it for this one.
            if not getattr(main, "_said_no_timeout_plugin", False):
                print("run_pytest_batches: pytest-timeout is not installed, so "
                      "--per-test-timeout has no effect. A test that wedges "
                      "will use the whole job budget and name nothing. "
                      "`pip install \"pytest-timeout>=2.3,<3\"` to arm it.",
                      flush=True)
                main._said_no_timeout_plugin = True
        elif args.per_test_timeout > 0:
            # A JOB THAT IS KILLED BY ITS OWN BUDGET NAMES NOTHING. The Qt
            # suite learned this the expensive way and its comment records
            # it: a shard "reached 99%, then sat in silence until the
            # runner killed it", so the log named neither the test nor a
            # stack. A per-test ceiling turns a lost job into one named
            # failure.
            #
            # MEASURED HERE, and it is why this flag exists: on two
            # independent DISPATCHED runs -- which are exempt from the
            # cancellation storm, so they were not killed by a push --
            # `Fast / Full suite control` was cancelled at 1:30:17 and
            # again at 1:30:32 against a 90-minute budget, and `Minimum
            # dependencies` at 2:01:09 against 120 minutes. Both are
            # blocking jobs, so the branch could not go green whatever the
            # tests said, and neither run left a record of where the time
            # went.
            command.extend(["--timeout", str(args.per_test_timeout),
                            "--timeout-method", "thread"])
            if args.workers > 1:
                # --max-worker-restart=0 is what keeps the ceiling from
                # costing MORE than the hang it replaces: xdist otherwise
                # hands the very same test to a replacement worker, which
                # wedges again, so a deterministic hang pays the ceiling
                # once per restart. The same reasoning, and the same flag,
                # as `_pytest-suite.yml`.
                command.append("--max-worker-restart=0")
        if args.faulthandler_timeout > 0:
            command.extend([
                "-o", f"faulthandler_timeout={args.faulthandler_timeout}",
            ])
        command.extend(["-v", "--tb=short"])
        if (args.precollect_nonqt_batches and args.workers > 1
                and not _contains_automatically_qt_files(batch)
                and not all(path in confirmed for path in batch)):
            collection = [sys.executable, "-m", "pytest", *batch,
                          "-m", args.marker, "--collect-only", "-q", "-n", "0",
                          "--tb=short"]
            if args.faulthandler_timeout > 0:
                collection.extend([
                    "-o", f"faulthandler_timeout={args.faulthandler_timeout}",
                ])
            collection_env = dict(os.environ)
            collection_env.pop("SPACR_TEST_COUNT_DIR", None)
            collected = _run_bounded(collection, env=collection_env, timeout=args.batch_timeout)
            if collected.returncode == NO_TESTS_COLLECTED:
                print(f"pytest batch {number}/{len(batches)}: collection "
                      "selected no tests; no worker pool started", flush=True)
                continue
            if collected.returncode != 0:
                failed.append((number, int(collected.returncode), batch))
                continue
        result = _run_bounded(command, timeout=args.batch_timeout)
        if result.returncode not in (0, NO_TESTS_COLLECTED):
            # REMEMBERED, NOT RETURNED. The first failing status is what
            # the job exits with, so the signal is unchanged; what changes
            # is that the remaining batches still run and their failures
            # are still reported.
            failed.append((number, int(result.returncode), batch))
    if failed:
        # A BATCH NUMBER IS NOT A FILE NAME. Reading one back means
        # re-deriving the sorted file list and slicing it by the batch
        # size, which nobody does. Name the files instead: a batch that
        # ends in a segfault or a runner timeout prints no pytest summary
        # at all, so this list is the only record of what it was running.
        for number, code, batch in failed:
            print(
                f"batch {number} (exit {code}) ran: " + " ".join(batch),
                flush=True,
            )
        print(
            f"{len(failed)} of {len(batches)} batches failed: "
            + ", ".join(
                f"batch {number} (exit {code})"
                for number, code, _files in failed
            ),
            flush=True,
        )
        return failed[0][1]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
