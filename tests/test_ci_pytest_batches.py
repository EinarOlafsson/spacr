"""Contracts for the memory-bounded CI pytest runner."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import run_pytest_batches as runner


@pytest.fixture(autouse=True)
def _no_shard_of_the_job_running_this_file(monkeypatch):
    """A sharded CI job sets these for its own files; a test that wants a shard sets it itself."""
    for name in ("INDEX", "COUNT"):
        monkeypatch.delenv(f"SPACR_PYTEST_FILE_SHARD_{name}", raising=False)


def test_qt_precollection_preserves_execution_failures_and_later_batches(
    tmp_path, monkeypatch, capsys,
):
    for index in range(4):
        (tmp_path / f"test_{index}.py").write_text("", encoding="utf-8")
    calls = []
    statuses = iter((5, 0, 1, 2, runner.BATCH_TIMED_OUT))
    monkeypatch.setenv("SPACR_TEST_COUNT_DIR", str(tmp_path / "counts"))
    monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_INDEX", "1")
    monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_COUNT", "3")
    monkeypatch.setattr(runner, "_timeout_plugin_available", lambda: True)

    def run(command, *, timeout, env=None):
        import os
        assert os.environ["SPACR_PYTEST_FILE_SHARD_INDEX"] == "1"
        assert os.environ["SPACR_PYTEST_FILE_SHARD_COUNT"] == "3"
        assert timeout == 2700
        if "--collect-only" in command:
            assert "SPACR_TEST_COUNT_DIR" not in env
            assert env["SPACR_PYTEST_FILE_SHARD_INDEX"] == "1"
        else:
            assert env is None and os.environ["SPACR_TEST_COUNT_DIR"]
        calls.append(command)
        return SimpleNamespace(returncode=next(statuses))

    monkeypatch.setattr(runner, "_run_bounded", run)
    assert runner.main([
        str(tmp_path), "--marker", "qt and not slow", "--batch-size", "1",
        "--workers", "2", "--precollect-nonqt-batches",
        "--batch-timeout", "2700", "--faulthandler-timeout", "900",
        "--per-test-timeout", "1200",
    ]) == 1
    assert len(calls) == 5
    collected = [command for command in calls if "--collect-only" in command]
    assert len(collected) == 4
    assert all(command[command.index("-n") + 1] == "0" for command in collected)
    assert all("faulthandler_timeout=900" in command for command in calls)
    [executed] = [command for command in calls if "--collect-only" not in command]
    assert executed[3:executed.index("-m", 3)] == [str(tmp_path / "test_1.py")]
    assert executed[executed.index("-n") + 1] == "2"
    assert executed[executed.index("--timeout") + 1] == "1200"
    assert "--max-worker-restart=0" in executed
    assert "3 of 4 batches failed" in capsys.readouterr().out


@pytest.mark.parametrize("marker", ["not qt", "qt or slow", "qt and not qt", "slow"])
def test_qt_precollection_refuses_nonconjunctive_selection(tmp_path, marker):
    with pytest.raises(ValueError, match="positive Qt conjunction"):
        runner.main([str(tmp_path), "--marker", marker,
                     "--precollect-nonqt-batches"])


@pytest.mark.parametrize("collection_error", [False, True])
def test_real_qt_precollection_keeps_explicit_and_automatic_tests(
    tmp_path, collection_error,
):
    import json
    import os
    import subprocess
    import sys

    tests = tmp_path / "tests"
    (tests / "qt").mkdir(parents=True)
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    qt: Qt tests\n    slow: slow tests\n")
    (tests / "conftest.py").write_text('''import json
from pathlib import Path
import pytest

def pytest_collection_modifyitems(config, items):
    for item in items:
        if "qt" in item.path.parts:
            item.add_marker(pytest.mark.qt)
    with Path("collection.jsonl").open("a") as stream:
        stream.write(json.dumps({"worker": getattr(config, "workerinput", {}).get("workerid"), "n": config.getoption("numprocesses"), "files": sorted({item.path.name for item in items})}) + "\\n")

def pytest_runtest_logreport(report):
    if report.when == "call":
        with Path("executed.txt").open("a") as stream:
            stream.write(report.nodeid + "\\n")
''')
    (tests / "test_empty.py").write_text("def test_not_qt(): pass\n")
    (tests / "test_explicit.py").write_text(
        "import pytest\n@pytest.mark.qt\ndef test_selected(): pass\n"
        "@pytest.mark.qt\n@pytest.mark.slow\ndef test_excluded(): pass\n")
    (tests / "qt/test_auto.py").write_text("def test_automatic(): pass\n")
    if collection_error:
        (tests / "test_0_fault.py").write_text(
            "raise RuntimeError('collection remains a failure')\n")
    counts = tmp_path / "counts"
    root = Path(runner.__file__).resolve().parents[1]
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTEST_ADDOPTS="-p xdist.plugin -p tools.test_count_badge -n 2",
               PYTHONPATH=str(root), SPACR_TEST_COUNT_DIR=str(counts))
    env.pop("SPACR_TEST_COUNT_OWNER_PID", None)
    env.pop("SPACR_TEST_COUNT_SESSION", None)
    script = Path(runner.__file__).resolve()
    result = subprocess.run([
        sys.executable, str(script), "tests", "--marker", "qt and not slow",
        "--batch-size", "1", "--workers", "2",
        "--precollect-nonqt-batches", "--batch-timeout", "30",
    ], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == (2 if collection_error else 0), result.stdout + result.stderr
    executed = set((tmp_path / "executed.txt").read_text().splitlines())
    assert executed == {"tests/qt/test_auto.py::test_automatic",
                        "tests/test_explicit.py::test_selected"}
    records = [json.loads(line) for line in
               (tmp_path / "collection.jsonl").read_text().splitlines()]
    serial = [record for record in records if record["worker"] is None]
    expected = {("test_empty.py",), ("test_explicit.py",)}
    if collection_error:
        expected.add(())
        assert "1 of 4 batches failed" in result.stdout
    assert {tuple(record["files"]) for record in serial} == expected
    assert all(record["n"] == 0 for record in serial)
    assert "collection selected no tests; no worker pool started" in result.stdout
    from tools.test_count_badge import endpoint
    assert endpoint(counts)["message"] == "2/2"
    outcomes = {}
    for path in counts.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            outcomes.setdefault((row["session"], row["nodeid"]), set()).add(row["outcome"])
    assert outcomes and all("passed" in values for values in outcomes.values())


def test_test_files_are_recursive_sorted_and_deduplicated(tmp_path):
    first = tmp_path / "test_a.py"
    nested = tmp_path / "nested"
    nested.mkdir()
    second = nested / "test_b.py"
    ignored = nested / "helper.py"
    for path in (first, second, ignored):
        path.write_text("", encoding="utf-8")

    assert runner._test_files([str(tmp_path), str(first)]) == sorted([
        str(first), str(second),
    ])


def test_main_recycles_workers_and_accepts_an_empty_marker_batch(
    tmp_path, monkeypatch,
):
    for index in range(3):
        (tmp_path / f"test_{index}.py").write_text("", encoding="utf-8")

    commands = []
    statuses = iter((0, runner.NO_TESTS_COLLECTED))

    def run(command, check):
        commands.append(command)
        assert check is False
        return SimpleNamespace(returncode=next(statuses))

    monkeypatch.setattr(runner.subprocess, "run", run)

    assert runner.main([
        str(tmp_path), "--marker", "not slow",
        "--batch-size", "2", "--workers", "2",
    ]) == 0
    assert [len(command[3:command.index("-m", 3)]) for command in commands] == [
        2, 1,
    ]
    assert all(command[-6:] == [
        "-n", "2", "--dist", "loadfile", "-v", "--tb=short",
    ] for command in commands)


def test_qt_only_skip_preserves_global_batches_and_every_eligible_command(
    tmp_path, monkeypatch, capsys,
):
    tests = tmp_path / "tests"
    qt = tests / "qt"
    qt.mkdir(parents=True)
    for name in ("a", "b", "c"):
        (qt / f"test_{name}.py").write_text("def test_x(): pass\n", encoding="utf-8")
    for name in ("d", "e"):
        (tests / f"test_{name}.py").write_text("def test_x(): pass\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_timeout_plugin_available", lambda: True)
    calls = []

    def run(command, check):
        assert check is False
        calls.append(tuple(command))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    args = [str(tests), "--marker", "not qt and not slow",
            "--batch-size", "2", "--workers", "2",
            "--per-test-timeout", "300"]
    assert runner.main(args) == 0
    original = list(calls)
    calls.clear()
    assert runner.main([*args, "--skip-qt-only-batches"]) == 0
    assert calls == original[1:]
    assert [command[3:command.index("-m", 3)] for command in calls] == [
        (str(qt / "test_c.py"), str(tests / "test_d.py")),
        (str(tests / "test_e.py"),),
    ]
    assert "pytest batch 1/3: 2 files; all automatically qt-marked" in (
        capsys.readouterr().out)


@pytest.mark.parametrize("marker", ["not slow", "qt or not slow", "not qt or slow"])
def test_qt_only_skip_refuses_a_marker_that_can_select_qt(
    tmp_path, monkeypatch, marker,
):
    (tmp_path / "test_one.py").write_text("def test_x(): pass\n", encoding="utf-8")
    monkeypatch.setattr(runner.subprocess, "run", lambda *_a, **_kw: pytest.fail(
        "a rejected marker must not start pytest"))
    with pytest.raises(ValueError, match="requires a conjunction"):
        runner.main([str(tmp_path), "--marker", marker,
                     "--skip-qt-only-batches"])


def test_fast_and_minimum_opt_in_only_for_excluded_qt_batches():
    from tests.conftest import _automatic_ci_markers

    assert "qt" in _automatic_ci_markers(Path("tests/qt/test_example.py"))
    workflow = (Path(__file__).resolve().parents[1]
                / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert workflow.count("--skip-qt-only-batches") == 2


def test_ignored_paths_are_removed_before_batching_and_every_file_runs_once(
    tmp_path, monkeypatch,
):
    ignored_file = tmp_path / "test_ignored.py"
    ignored_directory = tmp_path / "ignored"
    ignored_directory.mkdir()
    ignored_nested = ignored_directory / "test_nested.py"
    selected = [tmp_path / f"test_selected_{index}.py" for index in range(5)]
    for path in [ignored_file, ignored_nested, *selected]:
        path.write_text("", encoding="utf-8")

    commands = []

    def run(command, check):
        commands.append(command)
        assert check is False
        return SimpleNamespace(returncode=1 if len(commands) == 1 else 0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    assert runner.main([
        str(tmp_path), str(selected[0]), "--marker", "qt and not slow",
        "--batch-size", "2", "--workers", "1",
        "--ignore", str(ignored_file), "--ignore", str(ignored_directory),
    ]) == 1

    batches = [command[3:command.index("-m", 3)] for command in commands]
    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [path for batch in batches for path in batch] == sorted(
        str(path) for path in selected)
    assert all(command[command.index("-m", 3) + 1] == "qt and not slow"
               for command in commands)


def test_batch_timeouts_reach_every_fresh_pytest_process(tmp_path, monkeypatch):
    for index in range(3):
        (tmp_path / f"test_{index}.py").write_text("", encoding="utf-8")
    commands = []
    monkeypatch.setattr(runner, "_timeout_plugin_available", lambda: True)

    def run(command, check):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    assert runner.main([
        str(tmp_path), "--marker", "qt", "--batch-size", "2",
        "--workers", "2", "--per-test-timeout", "1200",
        "--faulthandler-timeout", "900",
    ]) == 0
    assert len(commands) == 2
    for command in commands:
        assert command[command.index("--timeout") + 1] == "1200"
        assert command[command.index("--timeout-method") + 1] == "thread"
        assert "--max-worker-restart=0" in command
        assert command[command.index("-o") + 1] == "faulthandler_timeout=900"


def test_main_stops_at_the_first_real_failure(tmp_path, monkeypatch):
    (tmp_path / "test_one.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda _command, check: SimpleNamespace(returncode=2),
    )

    assert runner.main([str(tmp_path), "--marker", "not slow"]) == 2


@pytest.mark.parametrize("option,value", [
    ("--batch-size", "0"),
    ("--workers", "0"),
])
def test_main_rejects_non_positive_limits(tmp_path, option, value):
    (tmp_path / "test_one.py").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        runner.main([str(tmp_path), "--marker", "not slow", option, value])


def test_every_batch_runs_even_after_one_fails(monkeypatch, tmp_path):
    """A job that stops at the first failing batch reports a PREFIX.

    The batches partition the suite, so returning early means the batches
    after the failure never execute. Measured on one commit: the run
    stopped at batch 19 of 54, thirty-five batches never ran, and the job
    reported "one failure" -- while a file in batch 39 had three real
    failures that had gone unreported for days because no run reached it.
    """
    import subprocess

    from tools import run_pytest_batches as runner

    for name in ("a", "b", "c", "d"):
        (tmp_path / f"test_{name}.py").write_text("def test_x():\n    pass\n", encoding="utf-8")

    ran = []

    class _Result:
        def __init__(self, code):
            self.returncode = code

    def fake_run(command, check=False):
        batch = [c for c in command if c.endswith(".py")]
        ran.append(tuple(sorted(batch)))
        # The second batch fails; the rest must still be attempted.
        return _Result(1 if len(ran) == 2 else 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    status = runner.main([str(tmp_path), "--batch-size", "1", "--marker", "not slow"])

    assert len(ran) == 4, f"only {len(ran)} of 4 batches ran"
    assert status == 1, "the failing status must still be what the job exits with"


def test_the_summary_names_every_failing_batch(monkeypatch, tmp_path, capsys):
    """One line a reader can act on, rather than a count to go hunting for."""
    import subprocess

    from tools import run_pytest_batches as runner

    for name in ("a", "b", "c"):
        (tmp_path / f"test_{name}.py").write_text("def test_x():\n    pass\n", encoding="utf-8")

    seen = []

    class _Result:
        def __init__(self, code):
            self.returncode = code

    def fake_run(command, check=False):
        seen.append(1)
        return _Result(0 if len(seen) == 1 else 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner.main([str(tmp_path), "--batch-size", "1", "--marker", "not slow"])

    out = capsys.readouterr().out
    assert "2 of 3 batches failed" in out
    assert "batch 2" in out and "batch 3" in out


@pytest.mark.posix_only
def test_a_batch_past_its_ceiling_is_killed_with_its_children(tmp_path):
    """--batch-timeout ends the controller AND anything it started."""
    import sys
    import time

    marker = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(120)\n"
    )
    started = time.monotonic()
    result = runner._run_bounded([sys.executable, "-c", script], timeout=3)
    assert result.returncode == runner.BATCH_TIMED_OUT
    assert time.monotonic() - started < 60
    child = int(marker.read_text(encoding="utf-8"))
    import os
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        try:
            if os.waitpid(child, os.WNOHANG) != (0, 0):
                break
        except ChildProcessError:
            pass
        time.sleep(0.1)
    else:
        pytest.fail("the batch's child process outlived the batch timeout")


def test_a_batch_inside_its_ceiling_reports_its_own_status():
    import sys

    result = runner._run_bounded([sys.executable, "-c", "raise SystemExit(3)"],
                                 timeout=60)
    assert result.returncode == 3


def test_main_passes_the_batch_timeout_through(tmp_path, monkeypatch):
    (tmp_path / "test_0.py").write_text("", encoding="utf-8")
    seen = []

    def bounded(command, *, env=None, timeout=0):
        seen.append(timeout)
        return SimpleNamespace(returncode=runner.BATCH_TIMED_OUT)

    monkeypatch.setattr(runner, "_run_bounded", bounded)
    status = runner.main([str(tmp_path), "--marker", "", "--workers", "1",
                          "--batch-timeout", "12"])
    assert seen == [12.0]
    assert status == runner.BATCH_TIMED_OUT


@pytest.mark.parametrize('outcome', ['pass', 'failure', 'empty', 'collection-error'])
def test_serial_selection_recycles_selected_files_without_counting_collection(tmp_path, outcome):
    import json
    import os
    import subprocess
    import sys
    from tools.test_count_badge import endpoint

    root = Path(__file__).resolve().parents[1]
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tmp_path / 'pytest.ini').write_text(
        '[pytest]\nmarkers =\n    slow: slow tests\n    heavy: heavy tests\n    network: network tests\n')
    (tests / 'conftest.py').write_text('''import json
import os
from pathlib import Path

def pytest_collection_finish(session):
    with Path('collections.jsonl').open('a') as stream:
        stream.write(json.dumps({'pid': os.getpid(), 'worker': getattr(session.config, 'workerinput', None), 'workers': session.config.getoption('numprocesses'), 'files': sorted({item.path.name for item in session.items}), 'shard': [os.environ.get('SPACR_PYTEST_FILE_SHARD_INDEX'), os.environ.get('SPACR_PYTEST_FILE_SHARD_COUNT')]}) + '\\n')

def pytest_runtest_logreport(report):
    if report.when == 'call':
        with Path('executed.txt').open('a') as stream:
            stream.write(report.nodeid + '\\n')
''')
    for name, marker in [('a', 'slow'), ('b', 'heavy'), ('e', 'heavy')]:
        body = 'assert False' if outcome == 'failure' and name == 'b' else 'pass'
        (tests / f'test_{name}.py').write_text(
            f'import pytest\n@pytest.mark.{marker}\ndef test_selected(): {body}\n')
    (tests / 'test_c.py').write_text(
        'import pytest\n@pytest.mark.slow\n@pytest.mark.network\ndef test_excluded(): assert False\n')
    (tests / 'test_d.py').write_text('def test_not_selected(): assert False\n')
    ignored = tests / 'ignored'
    ignored.mkdir()
    (ignored / 'test_error.py').write_text("raise RuntimeError('ignored input')\n")
    if outcome == 'collection-error':
        # Names the marker, so the text prefilter (cired11) keeps it and its
        # collection error still fails the job; a file naming no needed
        # marker cannot hold a selected test and is never imported.
        (tests / 'test_fault.py').write_text(
            "import pytest\nraise RuntimeError('collection stays a failure')\n"
            "@pytest.mark.slow\ndef test_never(): pass\n")
    counts = tmp_path / 'counts'
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
               PYTHONPATH=str(root), SPACR_TEST_COUNT_DIR=str(counts),
               PYTEST_ADDOPTS='-p xdist.plugin -p tools.test_count_badge -n 2',
               SPACR_PYTEST_FILE_SHARD_INDEX='2', SPACR_PYTEST_FILE_SHARD_COUNT='7')
    env.pop('SPACR_TEST_COUNT_OWNER_PID', None)
    env.pop('SPACR_TEST_COUNT_SESSION', None)
    marker = 'slow and heavy' if outcome == 'empty' else '(slow or heavy) and not network'
    result = subprocess.run([
        sys.executable, str(Path(runner.__file__).resolve()), 'tests',
        '--marker', marker, '--collect-selected-files', '--batch-size', '1',
        '--workers', '1', '--batch-timeout', '30', '--ignore', str(ignored),
    ], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == {'pass': 0, 'failure': 1, 'empty': 0, 'collection-error': 2}[outcome], result.stdout + result.stderr
    if outcome == 'empty':
        # No file names both slow and heavy, so the text prefilter (cired11)
        # leaves nothing to collect and no pytest process starts at all.
        assert not (tmp_path / 'collections.jsonl').exists()
        assert 'pytest collection selected no files' in result.stdout
        assert not (tmp_path / 'executed.txt').exists()
        assert not list(counts.glob('*.jsonl'))
        return
    records = [json.loads(line) for line in (tmp_path / 'collections.jsonl').read_text().splitlines()]
    assert all(record['worker'] is None and record['workers'] == 0 for record in records)
    assert all(record['shard'] == ['2', '7'] for record in records)
    if outcome == 'collection-error':
        assert len(records) == 1
        assert not (tmp_path / 'executed.txt').exists()
        assert not list(counts.glob('*.jsonl'))
        return
    expected = {f'tests/test_{name}.py::test_selected' for name in ('a', 'b', 'e')}
    assert (tmp_path / 'executed.txt').read_text().splitlines() == sorted(expected)
    assert len(records) == 4 and len({record['pid'] for record in records}) == 4
    assert records[0]['files'] == ['test_a.py', 'test_b.py', 'test_e.py']
    assert [record['files'] for record in records[1:]] == [['test_a.py'], ['test_b.py'], ['test_e.py']]
    assert '1 of 3 batches failed' in result.stdout if outcome == 'failure' else 'failed' not in result.stdout
    reported = endpoint(counts)
    assert reported['total'] == 3
    assert reported['passed'] == (2 if outcome == 'failure' else 3)


def test_only_slow_opts_into_serial_selected_file_batches():
    import yaml

    root = Path(__file__).resolve().parents[1]
    jobs = yaml.safe_load((root / '.github/workflows/tests.yml').read_text())['jobs']
    slow = jobs['slow']['with']
    assert slow['batch_size'] == 8 and slow['collect_selected_files'] is True
    assert slow.get('xdist_workers', 0) == 0
    assert slow['marker_expression'] == '(slow or heavy) and not gpu and not network and not nas and not gui'
    assert slow['timeout_minutes'] == 90
    assert all(not job.get('with', {}).get('collect_selected_files', False)
               for name, job in jobs.items() if name != 'slow')
    reusable = yaml.safe_load((root / '.github/workflows/_pytest-suite.yml').read_text())
    inputs = reusable.get('on', reusable.get(True))['workflow_call']['inputs']
    assert inputs['collect_selected_files']['default'] is False
    assert inputs['xdist_workers']['default'] == 0


def test_the_file_shard_is_the_one_conftest_keeps():
    import ast
    import hashlib

    conftest = runner.REPO_ROOT / "tests" / "conftest.py"
    tree = ast.parse(conftest.read_text(encoding="utf-8"))
    [function] = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_ci_file_shard"]
    namespace = {"Path": Path, "_REPO_ROOT": runner.REPO_ROOT, "_hashlib": hashlib}
    exec(compile(ast.Module([function], []), str(conftest), "exec"), namespace)
    reference = namespace["_ci_file_shard"]
    files = runner._test_files([str(runner.REPO_ROOT / "tests")])
    assert len(files) > 100
    relative = [str(Path(path).relative_to(runner.REPO_ROOT)) for path in files[:50]]
    for count in (3, 6, 12):
        assert all(runner.file_shard(path, count) == reference(path, count)
                   for path in files)
        assert [runner.file_shard(path, count) for path in files[:50]] == [
            reference(runner.REPO_ROOT / path, count) for path in relative]


def test_selecting_the_file_shard_batches_only_that_shards_files(
    tmp_path, monkeypatch, capsys,
):
    for index in range(12):
        (tmp_path / f"test_{index}.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_INDEX", "1")
    monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_COUNT", "3")
    commands = []

    def run(command, *, timeout, env=None):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "_run_bounded", run)
    assert runner.main([str(tmp_path), "--marker", "qt", "--batch-size", "2",
                        "--select-file-shard"]) == 0
    files = runner._test_files([str(tmp_path)])
    expected = [path for path in files if runner.file_shard(path, 3) == 1]
    assert 0 < len(expected) < len(files)
    ran = [path for command in commands for path in command[3:command.index("-m", 3)]]
    assert ran == expected
    assert len(commands) == (len(expected) + 1) // 2
    assert f"file shard 1 of 3: {len(expected)} of 12 files" in capsys.readouterr().out


@pytest.mark.parametrize("count", [None, "1", "3"])
def test_the_jobs_without_qt_batch_only_their_own_files_without_the_flag(
    tmp_path, monkeypatch, count,
):
    """The control shard 3 of 5 started 192 batches for a fifth of the files and hit 180 minutes."""
    for index in range(12):
        (tmp_path / f"test_{index}.py").write_text("", encoding="utf-8")
    for name in ("INDEX", "COUNT"):
        monkeypatch.delenv(f"SPACR_PYTEST_FILE_SHARD_{name}", raising=False)
    if count:
        monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_COUNT", count)
    files = runner._test_files([str(tmp_path)])
    ran = {}
    for index in range(int(count or 1)):
        if count:
            monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_INDEX", str(index))
        commands = []
        monkeypatch.setattr(runner, "_run_bounded", lambda command, *, timeout, env=None:
                            commands.append(command) or SimpleNamespace(returncode=0))
        assert runner.main([str(tmp_path), "--marker", "not qt", "--batch-size", "1",
                            "--skip-qt-only-batches"]) == 0
        ran[index] = [path for command in commands for path in command[3:command.index("-m", 3)]]
        assert ran[index] == [p for p in files if runner.file_shard(p, int(count or 1)) == index]
    assert sorted(path for paths in ran.values() for path in paths) == sorted(files)


def test_an_out_of_range_shard_is_refused(tmp_path, monkeypatch):
    (tmp_path / "test_a.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_INDEX", "3")
    monkeypatch.setenv("SPACR_PYTEST_FILE_SHARD_COUNT", "3")
    with pytest.raises(ValueError, match="must be within"):
        runner.main([str(tmp_path), "--marker", "qt", "--select-file-shard"])


def test_preselection_drops_empty_files_and_skips_their_batch_collection(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tests" / "qt").mkdir(parents=True)
    names = ["tests/qt/test_q.py", "tests/test_a.py", "tests/test_b.py",
             "tests/test_c.py", "tests/test_d.py"]
    for name in names:
        (tmp_path / name).write_text("", encoding="utf-8")
    preselections = []

    def collect(files, marker, *, timeout=0, faulthandler_timeout=0):
        preselections.append(list(files))
        assert "tests/qt/test_q.py" not in files and marker == "qt and not slow"
        assert timeout == 60 and faulthandler_timeout == 30
        if "tests/test_d.py" in files:
            return 2, []
        return 0, [path for path in files if path.endswith("test_b.py")]

    commands = []

    def run(command, *, timeout, env=None):
        commands.append(command)
        return SimpleNamespace(returncode=runner.NO_TESTS_COLLECTED
                               if "--collect-only" in command else 0)

    monkeypatch.setattr(runner, "PRESELECT_CHUNK", 2)
    monkeypatch.setattr(runner, "_collect_selected_files", collect)
    monkeypatch.setattr(runner, "_run_bounded", run)
    assert runner.main(["tests", "--marker", "qt and not slow", "--batch-size", "1",
                        "--workers", "2", "--precollect-nonqt-batches",
                        "--preselect-nonqt-files", "--batch-timeout", "60",
                        "--faulthandler-timeout", "30"]) == 0
    assert preselections == [["tests/test_a.py", "tests/test_b.py"],
                             ["tests/test_c.py", "tests/test_d.py"]]
    batches = [(command[3], "--collect-only" in command) for command in commands]
    assert batches == [
        ("tests/qt/test_q.py", False),
        ("tests/test_b.py", False),
        ("tests/test_c.py", True),
        ("tests/test_d.py", True),
    ]
    out = capsys.readouterr().out
    assert "exited 2; keeping them for per-batch collection" in out
    assert "3 of 4 files outside tests/qt select a test" in out


def test_preselection_needs_the_per_batch_collection(tmp_path):
    (tmp_path / "test_a.py").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="requires --precollect-nonqt-batches"):
        runner.main([str(tmp_path), "--marker", "qt", "--preselect-nonqt-files"])


def test_suite_selection_collects_in_bounded_chunks(monkeypatch, capsys):
    """Each chunk is its own process with the whole timeout; a failure stops it."""
    calls = []

    def chunk(files, marker, *, timeout=0, faulthandler_timeout=0):
        calls.append((list(files), timeout))
        if "tests/test_e.py" in files:
            return 124, []
        return 0, [path for path in files if path != "tests/test_b.py"]

    monkeypatch.setattr(runner, "COLLECT_CHUNK", 2)
    monkeypatch.setattr(runner, "_collect_selected_chunk", chunk)
    files = ["tests/test_d.py", "tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]
    assert runner._collect_selected_files(files, "slow", timeout=60) == (
        0, ["tests/test_a.py", "tests/test_c.py", "tests/test_d.py"])
    assert calls == [(files[:2], 60), (files[2:], 60)]
    assert "collecting chunk 2/2 (2 files)" in capsys.readouterr().out
    assert runner._collect_selected_files(files + ["tests/test_e.py"], "slow",
                                          timeout=60) == (124, [])


@pytest.mark.parametrize("marker, text, expected", [
    ("(slow or heavy) and not gpu and not network", "@pytest.mark.slow", True),
    ("(slow or heavy) and not gpu and not network", "@pytest.mark.heavy\n@pytest.mark.gpu", True),
    ("(slow or heavy) and not gpu and not network", "def test_fast(): pass", False),
    ("(slow or heavy) and not gpu and not network", "a slower path", False),
    ("slow and heavy", "@pytest.mark.slow", False),
    ("slow and heavy", "@pytest.mark.slow\n@pytest.mark.heavy", True),
])
def test_the_text_prefilter_keeps_every_file_that_can_hold_a_selected_test(
        marker, text, expected):
    """A negated marker counts as absent, so mentioning it never drops a file."""
    assert runner._marker_prefilter(marker)(text) is expected


@pytest.mark.parametrize("marker", [
    "not qt and not slow",          # nothing positive to look for
    "qt and not slow",              # qt comes from the path, not the text
    "integration",                  # likewise
    "not (slow or heavy)",          # negation over a group
    "slow and not slow",            # both polarities
    "slow and (",                   # not an expression
])
def test_no_prefilter_where_the_text_cannot_decide(marker):
    assert runner._marker_prefilter(marker) is None


def test_selection_collects_only_files_naming_a_needed_marker(tmp_path, capsys):
    named = tmp_path / "test_named.py"
    named.write_text("import pytest\n@pytest.mark.slow\ndef test_x(): pass\n")
    prose = tmp_path / "test_prose.py"
    prose.write_text("# documents the Slow job\ndef test_x(): pass\n")
    silent = tmp_path / "test_silent.py"
    silent.write_text("def test_x(): pass\n")
    files = [str(named), str(silent), str(prose)]
    assert runner._files_that_can_select(files, "slow and not gpu") == [
        str(named), str(prose)]
    assert "2 of 3 files name a marker" in capsys.readouterr().out
    assert runner._files_that_can_select(files, "not slow") == files
