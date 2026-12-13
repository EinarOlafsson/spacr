"""Build ``tests/data/preset_resolution/table.json``: what old spaCR versions made of the keys a preset fills.

Each settings schema version is run with its OWN code: the commits of the main
branch are grouped by ``SETTINGS_SCHEMA_VERSION``, ``spacr/`` of the first and
the last commit of each group is exported with ``git archive``, and a settings
file stamped with that version goes through that commit's
``cli.resolve_settings``, ``ops_defaults``, ``ops_decode.resolve_settings`` and
``ops_tvn.resolve_profile_settings``. Nothing is decoded and no value is taken
from the code under test.

    python tools/build_preset_resolution_table.py --head <commit> [--jobs 2]

The table holds one column per group of neighbouring versions that resolve
every case alike, with the stamps and the commits of the column.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "tests" / "data" / "preset_resolution" / "table.json"
FIRST_DAY = "2026-11-12"
STAMP = "spacr_settings_version"
DECODE, PROFILE = "ops_decode_preset", "ops_profile_recipe"
#: Selector values each key is tried under; None leaves the selector unset.
SELECTORS = {DECODE: (None, "none", "rule_a_s2"),
             PROFILE: (None, "legacy_median", "cell_tvn_nt", "brieflow_aggregate")}


def _git(*args, text=True):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=text).stdout


def version_groups(head):
    """``[stamp, first commit, last commit]`` of each run of one schema version on the main branch."""
    commits = _git("log", "--first-parent", "--reverse", "--format=%H",
                   f"--since={FIRST_DAY}", head).split()
    blobs = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "--batch-check=%(objectname)"],
        input="\n".join(f"{c}:spacr/settings.py" for c in commits),
        capture_output=True, text=True, check=True).stdout.split("\n")
    stamps, groups = {}, []
    for commit, blob in zip(commits, blobs):
        if blob not in stamps:
            found = re.search(r"^SETTINGS_SCHEMA_VERSION = (\d+)",
                              _git("cat-file", "blob", blob), re.M)
            stamps[blob] = int(found[1]) if found else 0
        if not stamps[blob]:
            continue
        if not groups or groups[-1][0] != stamps[blob]:
            groups.append([stamps[blob], commit, commit])
        groups[-1][2] = commit
    return groups


def _worker(request):
    """Run inside an exported tree: resolve the cases of ``request`` and print them as JSON."""
    import logging

    logging.disable(logging.CRITICAL)
    from spacr import cli, ops_decode, ops_tvn
    from spacr.ops_settings import OPS_DEFAULTS, ops_defaults
    from spacr.settings import SETTINGS_SCHEMA_VERSION

    ops = cli.resolve_module("ops")
    keys = request["keys"]

    def resolve(given):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Key", "Value"])
                writer.writerow([STAMP, SETTINGS_SCHEMA_VERSION])
                # A real file names its plate; one with no key at all carried no
                # record in any version and is not a case of this table.
                writer.writerow(["plate", "P1"])
                writer.writerows(given.items())
            loaded = ops_defaults(cli.resolve_settings(ops, path))
        done = ops_decode.resolve_settings(loaded)
        profile = getattr(ops_tvn, "resolve_profile_settings", None)
        profile = profile(loaded)[1] if profile else loaded
        return {key: (profile if selector == PROFILE else done).get(key)
                for selector, names in keys.items() for key in names}

    out = {"stamp": SETTINGS_SCHEMA_VERSION, "cases": {}}
    out["defaults"] = {k: OPS_DEFAULTS.get(k) for names in keys.values() for k in names}
    out["presets"] = {**getattr(ops_decode, "DECODE_PRESETS", {}),
                      **getattr(ops_tvn, "PROFILE_PRESETS", {})}
    for selector, names in SELECTORS.items():
        for name in names:
            given = {} if name is None else {selector: name}
            try:
                base = resolve(given)
            except Exception as error:  # noqa: BLE001 - the version has no such preset
                out["cases"][f"{selector}={name}"] = f"refused: {type(error).__name__}"
                continue
            row = out["cases"][f"{selector}={name}"] = {
                "unset": {key: base[key] for key in keys[selector]}, "set": {}}
            for key in keys[selector]:
                for value in request["values"].get(key, ()):
                    got = resolve({**given, key: value})
                    row["set"].setdefault(key, []).append(got[key])
                    other = {k: v for k, v in got.items() if k != key and v != base[k]}
                    if other:
                        row.setdefault("side effects", {})[f"{key}={value}"] = other
    print("RESULT" + json.dumps(out, default=str))


def run_commit(commit, request, python):
    """Export ``spacr/`` of ``commit`` and run :func:`_worker` with it."""
    folder = Path(tempfile.mkdtemp(prefix=f"preset-{commit[:10]}-"))
    try:
        archive = subprocess.Popen(
            ["git", "-C", str(ROOT), "archive", commit, "spacr"], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(folder)], stdin=archive.stdout, check=True)
        archive.wait()
        shutil.copy(__file__, folder / "worker.py")
        done = subprocess.run(
            [python, str(folder / "worker.py"), "--worker"], input=json.dumps(request),
            cwd=folder, text=True, capture_output=True,
            env={**os.environ, "PYTHONPATH": str(folder), "PYTHONDONTWRITEBYTECODE": "1",
                 "QT_QPA_PLATFORM": "offscreen", "OMP_NUM_THREADS": "1",
                 "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        for line in done.stdout.splitlines():
            if line.startswith("RESULT"):
                return json.loads(line[6:])
        return {"error": (done.stderr or done.stdout).strip().splitlines()[-1:]}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _another(value):
    """A value of the same type that is no version's default or preset value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value + 7 if isinstance(value, int) else round(value * 0.77 + 0.013, 4)


def preset_keys(results):
    """``selector -> keys`` any version's presets fill, plus the keys 'none' fills."""
    decode, profile = set(), set()
    for result in results:
        for name, rows in result.get("presets", {}).items():
            (profile if name in SELECTORS[PROFILE] else decode).update(rows)
    return {DECODE: sorted(decode), PROFILE: sorted(profile)}


def build(head, jobs, python, raw=None):
    """Run every group; a commit already in the ``raw`` file is not run again."""
    groups = version_groups(head)
    commits = list(dict.fromkeys(c for _s, first, last in groups for c in (first, last)))
    if raw and Path(raw).exists():
        saved = json.loads(Path(raw).read_text())
        ask, full = saved["ask"], saved["full"]
        commits = [c for c in commits if c not in full]
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            new = list(pool.map(lambda c: run_commit(c, ask, python), commits))
        known = set(sum(ask["keys"].values(), []))
        added = set(sum(preset_keys(new).values(), [])) - known
        if added:
            raise SystemExit(f"a preset fills new keys {sorted(added)}; delete {raw} and run again")
        full.update(zip(commits, new))
        Path(raw).write_text(json.dumps({"groups": groups, "ask": ask, "full": full}, indent=1))
        return groups, ask, full
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        empty = {"keys": {DECODE: [], PROFILE: []}, "values": {}}
        first = list(pool.map(lambda c: run_commit(c, empty, python), commits))
        keys = preset_keys(first)
        ask = {"keys": keys, "values": {}}
        seen = list(pool.map(lambda c: run_commit(c, ask, python), commits))
        for names in keys.values():
            for key in names:
                values = []
                for result in seen:
                    for value in (result.get("defaults", {}).get(key),
                                  *(rows.get(key) for rows in result.get("presets", {}).values())):
                        if value is not None and value not in values:
                            values.append(value)
                values = [v for i, v in enumerate(values)
                          if not any(v == u and type(v) is type(u) for u in values[:i])]
                if values and _another(values[0]) is not None:
                    values.append(_another(values[0]))
                ask["values"][key] = values
        full = dict(zip(commits, pool.map(lambda c: run_commit(c, ask, python), commits)))
    if raw:
        Path(raw).write_text(json.dumps({"groups": groups, "ask": ask, "full": full}, indent=1))
    return groups, ask, full


def table(groups, ask, full):
    """The committed table: one band per run of neighbouring stamps that resolve alike.

    A stamp is represented by its last commit on the main branch. A stamp whose
    first and last commit differ is listed under ``"changed within a stamp"``.

    :returns: ``{"values": key -> values tried, "bands": [...], ...}``; a band's
        ``set`` lists only the values that did not survive, as
        ``key -> {position in values: result}``.
    """
    def rows(commit):
        out = {}
        for case, row in full[commit]["cases"].items():
            if isinstance(row, str):
                out[case] = row
                continue
            if row.get("side effects"):
                raise ValueError(f"{commit}: {case}: a key changed another: {row['side effects']}")
            changed = {}
            for key, got in row["set"].items():
                lost = {str(i): value for i, (asked, value) in
                        enumerate(zip(ask["values"][key], got)) if value != asked}
                if lost:
                    changed[key] = lost
            out[case] = {"unset": row["unset"], "set": changed}
        return out

    last, unsteady = {}, []
    for stamp, first, commit in groups:
        before = last.get(stamp, (first, None))[0]
        last[stamp] = (before, commit)
    for stamp, (first, commit) in last.items():
        if rows(first) != rows(commit):
            unsteady.append([stamp, first, commit])
    bands = []
    for stamp in sorted(last):
        here = rows(last[stamp][1])
        if not bands or bands[-1]["cases"] != here:
            bands.append({"stamps": [], "commits": [], "cases": here})
        bands[-1]["stamps"].append(stamp)
        bands[-1]["commits"].append(last[stamp][1])
    return {"made by": "tools/build_preset_resolution_table.py", "keys": ask["keys"],
            "values": ask["values"], "changed within a stamp": unsteady, "bands": bands}


def _dump(value):
    """``value`` as JSON with one line per stamp list, case and preset key map."""
    def walk(item, depth):
        flat = json.dumps(item, sort_keys=isinstance(item, dict) and depth > 3)
        if len(flat) < 110 or depth > 5 or not isinstance(item, (dict, list)):
            return flat
        pad = " " * (depth + 1)
        if isinstance(item, dict):
            body = [f"{pad}{json.dumps(k)}: {walk(v, depth + 1)}" for k, v in item.items()]
            return "{\n" + ",\n".join(body) + "\n" + " " * depth + "}"
        body = [pad + walk(v, depth + 1) for v in item]
        return "[\n" + ",\n".join(body) + "\n" + " " * depth + "]"
    return walk(value, 0) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--raw", help="keep every commit's own result here; commits already in it are not run again")
    args = parser.parse_args()
    if args.worker:
        _worker(json.load(sys.stdin))
        return
    made = build(args.head, args.jobs, sys.executable, args.raw)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(_dump(table(*made)), encoding="utf-8")


if __name__ == "__main__":
    main()
