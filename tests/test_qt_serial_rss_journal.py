"""The serial Qt journal keeps file and failure evidence through hard exits."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.pytest_plugins import qt_serial_rss_journal as journal_plugin

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="journal reads /proc")


def _run_two_files(tmp_path: Path, second_body: str, first_body: str | None = None,
                   *, fault_log: bool = False):
    """Run two tiny tests in one process with an isolated journal."""
    first = tmp_path / "test_first.py"
    second = tmp_path / "test_second.py"
    first.write_text(
        first_body or "def test_first():\n    assert True\n", encoding="utf-8"
    )
    second.write_text(second_body, encoding="utf-8")
    journal = tmp_path / "file-rss.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["SPACR_QT_SERIAL_RSS_JOURNAL"] = str(journal)
    env.pop("SPACR_QT_SERIAL_FAULT_LOG", None)
    if fault_log:
        env["SPACR_QT_SERIAL_FAULT_LOG"] = str(tmp_path / "fatal-python.log")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:randomly",
            "-p",
            "tools.pytest_plugins.qt_serial_rss_journal",
            str(first),
            str(second),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    records = [
        json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()
    ]
    return result, records


def test_a_normal_failure_records_both_completed_file_boundaries(tmp_path):
    """A red assertion still leaves a complete ordered RSS accounting."""
    result, records = _run_two_files(tmp_path, "def test_second():\n    assert False\n")
    assert result.returncode == 1, result.stderr
    assert [row["event"] for row in records] == [
        "session_start",
        "collection",
        "file_begin",
        "file_end",
        "file_begin",
        "test_failure",
        "file_end",
        "session_finish",
    ]
    assert records[1]["tests"] == 2 and records[1]["files"] == 2
    assert records[3]["file"] == "test_first.py"
    assert records[5]["nodeid"].endswith("test_second.py::test_second")
    assert records[5]["when"] == "call"
    assert "assert False" in records[5]["detail"]
    assert records[5]["detail_truncated"] is False
    assert records[6]["file"] == "test_second.py"
    assert records[-1]["exitstatus"] == 1
    assert records[-1]["completed_files"] == 2
    assert all(row["rss_bytes"] > 0 for row in records)
    for row in records:
        if row["event"] in ("file_begin", "file_end"):
            assert row["cached_qt_widgets"] is None
            assert row["cached_qt_top_levels"] is None


def test_the_root_fixture_snapshot_is_read_without_querying_qt(request, monkeypatch):
    """The real pytest plugin registration exposes only cached Python ints."""
    name = str((request.config.rootpath / "tests" / "conftest.py").resolve())
    root_fixture = request.config.pluginmanager.get_plugin(name)
    assert root_fixture is not None

    class ForbiddenQt:
        def __getattr__(self, name):
            raise AssertionError(f"Qt was queried for {name}")

    original_import = builtins.__import__

    def forbidden_import(name, *args, **kwargs):
        if name == "PySide6" or name.startswith("PySide6."):
            raise AssertionError(f"Qt was imported for {name}")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(root_fixture, "_LAST_LIVE_WIDGET_COUNT", (41, 7))
        patch.setitem(sys.modules, "PySide6.QtWidgets", ForbiddenQt())
        patch.setattr(builtins, "__import__", forbidden_import)
        assert journal_plugin._cached_qt_counts(request.config) == {
            "cached_qt_widgets": 41,
            "cached_qt_top_levels": 7,
        }


@pytest.mark.parametrize(
    ("cached", "expected"),
    [
        ((0, 0), (0, 0)),
        ((-1, 3), (None, 3)),
        ((12, -1), (12, None)),
        ((True, 4), (None, 4)),
        (("12", 4), (None, 4)),
        ((1,), (None, None)),
        (None, (None, None)),
    ],
)
def test_only_nonnegative_cached_integers_are_recorded(tmp_path, cached, expected):
    """Unknown or malformed fixture snapshots never become live Qt queries."""
    expected_name = str((tmp_path / "tests" / "conftest.py").resolve())
    names = []

    def get_plugin(name):
        names.append(name)
        return SimpleNamespace(_LAST_LIVE_WIDGET_COUNT=cached)

    config = SimpleNamespace(
        rootpath=tmp_path,
        pluginmanager=SimpleNamespace(get_plugin=get_plugin),
    )
    counts = journal_plugin._cached_qt_counts(config)
    assert names == [expected_name]
    assert (counts["cached_qt_widgets"], counts["cached_qt_top_levels"]) == expected


def test_an_unregistered_root_fixture_reports_unknown_counts(tmp_path):
    """External tests with no root conftest still get explicit null fields."""
    config = SimpleNamespace(
        rootpath=tmp_path,
        pluginmanager=SimpleNamespace(get_plugin=lambda name: None),
    )
    assert journal_plugin._cached_qt_counts(config) == {
        "cached_qt_widgets": None,
        "cached_qt_top_levels": None,
    }


def test_a_root_fixture_without_a_snapshot_reports_unknown_counts(tmp_path):
    """A loaded conftest without the optional count leaves both fields null."""
    config = SimpleNamespace(
        rootpath=tmp_path,
        pluginmanager=SimpleNamespace(get_plugin=lambda name: SimpleNamespace()),
    )
    assert journal_plugin._cached_qt_counts(config) == {
        "cached_qt_widgets": None,
        "cached_qt_top_levels": None,
    }


def test_file_boundaries_record_the_snapshot_from_the_prior_teardown(
    tmp_path, monkeypatch
):
    """A new file sees the last safe fixture snapshot without asking Qt."""
    root_fixture = SimpleNamespace(_LAST_LIVE_WIDGET_COUNT=(1, 0))
    config = SimpleNamespace(
        rootpath=tmp_path,
        pluginmanager=SimpleNamespace(get_plugin=lambda name: root_fixture),
    )
    records = []
    with monkeypatch.context() as patch:
        patch.setattr(journal_plugin, "_identity_only", False)
        patch.setattr(journal_plugin, "_write", lambda event, **data:
                      records.append((event, data)))
        patch.setattr(journal_plugin, "_active_file", None)
        patch.setattr(journal_plugin, "_completed_files", 0)
        first = SimpleNamespace(path=tmp_path / "test_first.py", config=config,
                                nodeid="test_first.py::test_first")
        second = SimpleNamespace(path=tmp_path / "test_second.py", config=config,
                                 nodeid="test_second.py::test_second")
        journal_plugin.pytest_runtest_setup(first)
        root_fixture._LAST_LIVE_WIDGET_COUNT = (12, 3)
        journal_plugin.pytest_runtest_setup(second)
        root_fixture._LAST_LIVE_WIDGET_COUNT = (8, 2)
        journal_plugin.pytest_sessionfinish(SimpleNamespace(config=config), 0)
    assert [(event, data.get("cached_qt_widgets"),
             data.get("cached_qt_top_levels")) for event, data in records] == [
        ("file_begin", 1, 0),
        ("file_end", 12, 3),
        ("file_begin", 12, 3),
        ("file_end", 8, 2),
        ("session_finish", None, None),
    ]


def test_a_hard_exit_preserves_the_previous_file_and_running_file(tmp_path):
    """The memory guard's os._exit leaves synced evidence of the last start."""
    result, records = _run_two_files(
        tmp_path, "import os\n\ndef test_second():\n    os._exit(3)\n"
    )
    assert result.returncode == 3, result.stderr
    assert [row["event"] for row in records] == [
        "session_start",
        "collection",
        "file_begin",
        "file_end",
        "file_begin",
    ]
    assert records[3]["file"] == "test_first.py"
    assert records[-1]["file"] == "test_second.py"
    assert records[3]["hwm_bytes"] >= records[3]["rss_bytes"] > 0


def test_a_prior_failure_is_synced_before_a_later_hard_exit(tmp_path):
    """A native exit cannot erase the assertions from earlier test reports."""
    result, records = _run_two_files(
        tmp_path,
        "import os\n\ndef test_second():\n    os._exit(3)\n",
        first_body="def test_first():\n    assert 2 == 3\n",
    )
    assert result.returncode == 3, result.stderr
    assert [row["event"] for row in records] == [
        "session_start",
        "collection",
        "file_begin",
        "test_failure",
        "file_end",
        "file_begin",
    ]
    assert records[3]["nodeid"].endswith("test_first.py::test_first")
    assert "assert 2 == 3" in records[3]["detail"]
    assert records[3]["detail_chars"] == len(records[3]["detail"])
    assert records[-1]["file"] == "test_second.py"


def test_a_prior_application_redirect_cannot_steal_the_native_stack(tmp_path):
    """The next test's fatal signal reaches the owned serial artifact FD."""
    first = (
        "from pathlib import Path\n"
        "from spacr import logging_util\n"
        "from spacr.qt import app\n"
        "def test_first():\n"
        "    logging_util.log_dir = lambda: Path(__file__).parent\n"
        "    assert app._install_crash_dump()\n"
        "    app._CRASH_DUMP_FILE.close()\n"
    )
    second = (
        "import ctypes, resource\n"
        "def test_second():\n"
        "    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        "    ctypes.string_at(0)\n"
    )
    result, records = _run_two_files(
        tmp_path, second, first_body=first, fault_log=True
    )
    assert result.returncode == -11, result.stderr
    assert records[-1]["event"] == "file_begin"
    assert records[-1]["file"] == "test_second.py"
    stack = (tmp_path / "fatal-python.log").read_text(encoding="utf-8")
    assert "Fatal Python error: Segmentation fault" in stack
    assert "test_second" in stack


def test_a_normal_run_restores_the_prior_disabled_fault_handler(tmp_path):
    """The owned descriptor is closed after pytest returns normally."""
    test_file = tmp_path / "test_normal.py"
    test_file.write_text("def test_normal():\n    assert True\n", encoding="utf-8")
    script = tmp_path / "runner.py"
    script.write_text(
        "import faulthandler, pytest\n"
        "faulthandler.disable()\n"
        "code = pytest.main(['-q', '-p', 'no:randomly', "
        "'-p', 'no:faulthandler', '-p', "
        "'tools.pytest_plugins.qt_serial_rss_journal', "
        f"{str(test_file)!r}])\n"
        "from tools.pytest_plugins import qt_serial_rss_journal as plugin\n"
        "assert code == 0\n"
        "assert not faulthandler.is_enabled()\n"
        "assert plugin._fault_file is None\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["SPACR_QT_SERIAL_RSS_JOURNAL"] = str(tmp_path / "normal-rss.jsonl")
    env["SPACR_QT_SERIAL_FAULT_LOG"] = str(tmp_path / "normal-fault.log")
    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "normal-fault.log").exists()


@pytest.mark.parametrize('workers,hard_exit', [(0, False), (2, False), (0, True)])
def test_ordinary_mode_records_unique_identity_without_rss_qt_or_fault_hooks(tmp_path, workers, hard_exit):
    """Normal, xdist and abrupt workers each own a minimal durable identity."""
    evidence = tmp_path / 'native'
    (tmp_path / 'conftest.py').write_text(
        "import pytest\n"
        "from tools.pytest_plugins import qt_serial_rss_journal as plugin\n"
        "def forbidden(*args, **kwargs):\n"
        "    raise AssertionError('ordinary mode touched serial observer')\n"
        "@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_configure(config):\n"
        "    plugin._rss_sample = forbidden\n"
        "    plugin._cached_qt_counts = forbidden\n"
        "    plugin._arm_fault_log = forbidden\n",
        encoding='utf-8',
    )
    body = 'import os\ndef test_first():\n    os._exit(3)\n' if hard_exit else (
        'def test_first():\n    assert True\n')
    (tmp_path / 'test_first.py').write_text(body, encoding='utf-8')
    (tmp_path / 'test_second.py').write_text('def test_second():\n    assert True\n', encoding='utf-8')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env['SPACR_QT_NATIVE_EVIDENCE_DIR'] = str(evidence)
    env['GITHUB_SHA'] = 'exact-source'
    env.pop('SPACR_QT_SERIAL_RSS_JOURNAL', None)
    env.pop('SPACR_QT_SERIAL_FAULT_LOG', None)
    env.pop('PYTEST_ADDOPTS', None)
    argv = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:randomly', '-p',
            'tools.pytest_plugins.qt_serial_rss_journal', 'test_first.py', 'test_second.py']
    if workers:
        argv += ['-n', str(workers), '--dist', 'loadfile']
    result = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True,
                            timeout=120, check=False)
    assert result.returncode == (3 if hard_exit else 0), result.stdout + result.stderr
    journals = list(evidence.glob('process-*.jsonl'))
    assert len(journals) == (3 if workers else 1)
    pids = set()
    for path in journals:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [row['event'] for row in rows] == (
            ['session_start'] if hard_exit else ['session_start', 'session_finish'])
        first = rows[0]
        pids.add(first['pid'])
        assert first['source_sha'] == 'exact-source'
        assert first['root'] == str(tmp_path.resolve())
        assert first['mode'] == 'identity_only'
        assert Path(first['executable']).resolve() == Path(sys.executable).resolve()
        assert len(first['executable_sha256']) == 64
        assert int(first['process_start_ticks']) > 0
        assert first['boot_id']
        assert all(not any('rss' in key or 'qt' in key or 'fault' in key for key in row)
                   for row in rows)
    assert len(pids) == len(journals)


def test_post_flush_snapshot_observes_owned_deletion_without_extra_cleanup(
        qapp, qtbot, request, monkeypatch, tmp_path):
    """One real setup flush supplies primitive types and RSS once per file."""
    from PySide6.QtWidgets import QApplication, QWidget
    from shiboken6 import isValid
    from tests.qt.conftest import deferred_deletions_flushed

    class RetiredPhaseWidget(QWidget):
        pass

    class RetainedPhaseWidget(QWidget):
        pass

    retired = RetiredPhaseWidget()
    retained = RetainedPhaseWidget()
    qtbot.addWidget(retained)
    retained.setObjectName('/private/input/not-a-diagnostic-field')
    retired.deleteLater()
    assert isValid(retired)
    path = tmp_path / 'post-flush.jsonl'
    path.write_text('', encoding='utf-8')
    observer_name = 'tools.pytest_plugins.qt_serial_rss_journal'
    observer = request.config.pluginmanager.get_plugin(observer_name)
    registered = observer is None
    if registered:
        observer = types.ModuleType(observer_name)
        observer._needs_qt_post_flush = journal_plugin._needs_qt_post_flush
        observer._record_qt_post_flush = journal_plugin._record_qt_post_flush
        request.config.pluginmanager.register(observer, observer_name)
    flushes = []
    real_flush = QApplication.sendPostedEvents

    def owned_flush(receiver, kind):
        flushes.append((receiver, kind))
        return real_flush(receiver, kind)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(journal_plugin, '_journal', path)
            patch.setattr(journal_plugin, '_identity_only', False)
            patch.setattr(journal_plugin, '_pending_qt_post_flush', True)
            patch.setattr(journal_plugin, '_active_file', 'tests/qt/test_owned_phase.py')
            patch.setattr(QApplication, 'sendPostedEvents', owned_flush)
            phase = deferred_deletions_flushed.__wrapped__(qapp, request)
            assert next(phase) is qapp
            phase.close()
            assert len(flushes) == 1
            assert not isValid(retired) and isValid(retained)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(records) == 1
            record = records[0]
            assert record['event'] == 'qt_post_deferred_flush'
            assert record['phase'] == 'after_existing_setup_deferred_delete_flush'
            assert record['snapshot_available'] and record['rss_bytes'] > 0
            widgets = record['qt_type_histograms']['widgets']
            tops = record['qt_type_histograms']['top_levels']
            assert sum(widgets.values()) == record['cached_qt_widgets']
            assert sum(tops.values()) == record['cached_qt_top_levels']
            assert any(key.endswith('.RetainedPhaseWidget') and value == 1 for key, value in widgets.items())
            assert not any(key.endswith('.RetiredPhaseWidget') for key in widgets)
            assert '/private/input' not in path.read_text()
            second = deferred_deletions_flushed.__wrapped__(qapp, request)
            assert next(second) is qapp
            second.close()
            assert len(flushes) == 2
            assert len(path.read_text().splitlines()) == 1
            assert isValid(retained)
    finally:
        if registered:
            request.config.pluginmanager.unregister(observer)
