"""
Shared pytest fixtures + synthetic-data builders for the spacr test suite.

Everything in here is DETERMINISTIC (fixed seeds) so failures can be
reproduced from a git hash alone. Fixtures are session-scoped where the
generated object is read-only; per-test fixtures reset writable state.

Fixtures provided:
    tmp_project_dir    per-test temp dir that gets wiped after the test
    rng                numpy Generator seeded to 0
    synth_image_2d     2-D uint16 grayscale "microscopy" image
    synth_image_3d     3-D uint16 image (Z, H, W)
    synth_image_stack  4-D uint16 stack (T, C, H, W)
    synth_mask_2d      2-D int label mask with N connected blobs
    synth_masks_multi  dict of cell/nucleus/pathogen label masks
    synth_measurements pandas DataFrame with typical spacr columns
    synth_sqlite_db    file-backed sqlite with a minimal spacr schema

Two fixtures are gone with the Tkinter interface. `dark_style` returned
``spacr.gui_elements.set_dark_style(...)``, whose module is deleted, and
`tk_root` handed out a hidden ``tkinter.Tk`` that only Tk widgets ever
needed. Nothing spaCR ships draws through Tk any more, so a test that wants
a live widget builds a Qt one -- see `tests/qt/` and the `qtbot` fixture
pytest-qt provides.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest_plugins = ["tools.pytest_translation_compatibility", "tools.test_count_badge"]

# ---------------------------------------------------------------------------
# The suite is not allowed to take the machine down
# ---------------------------------------------------------------------------
#
# THIS HAS HAPPENED TWICE, on 2026-09-04. The first time VS Code died. The
# second time the kernel's OOM killer took gnome-shell with it and logged the
# maintainer out mid-session. A single pytest process had reached 92 GB.
#
# Two earlier attempts were the wrong shape:
#
#   * a daemon polling /proc/meminfo every three seconds and killing the
#     largest offender. Its log shows it firing five times -- 92.0, 90.7,
#     89.1, 75.1, 14.6 GB -- and losing anyway. A process climbing to ninety
#     gigabytes outruns a three-second poll.
#   * `tools/run_capped.sh`, a cgroup cap, which works perfectly and which
#     nothing obliges anyone to use. Every run that skipped it was unguarded.
#
# So the limit lives HERE, where it binds however pytest was started -- by a
# person, by CI, or by an agent that had never heard of the wrapper. A thread
# watches this process's own RSS and takes the process out at the ceiling.
#
# `os._exit` on purpose. A MemoryError raised into arbitrary test code is
# caught by arbitrary test code; an exception cannot be relied on to end a
# process that is already thrashing. This leaves a message on stderr saying
# exactly what happened, so the next reader is not left guessing at an exit
# code the way this one was.
#: 6 GB, and the number is about CONCURRENCY rather than about any one run.
#: A single test file needs two or three; the danger is a dozen pytest
#: processes at once, which is how 92 GB happened. Twelve of these is 72 GB
#: on a 125 GB machine, which leaves the desktop alive. Raise it deliberately
#: for a run that genuinely needs more.
_MEMORY_CEILING_GB = float(os.environ.get("SPACR_TEST_MEMORY_GB", "6"))

#: The pytest capture manager, kept by ``pytest_configure`` so the guard can
#: take fd 2 back from it before writing why the process is ending.
_CAPTURE = None


def _cgroup_memory_limit():
    """The kernel memory cap on this process's cgroup, in bytes, or None.

    Instruction 47, 2026-09-26: a full SERIAL ``pytest tests/qt`` run under
    ``tools/run_capped.sh 16G`` was ended at 28% by the 6 GB ceiling below,
    with 10 GB of its own kernel cap unused. The ceiling is about
    CONCURRENCY -- a dozen uncapped processes at once -- and a process the
    kernel already caps cannot be one of the dozen that take the machine
    down. So under a cap the guard fires just below THAT, where it can still
    say why, instead of at a number meant for uncapped runs.
    """
    try:
        with open(os.path.join("/proc", "self", "cgroup"),
                  encoding="ascii") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3 or parts[0] != "0":
            continue
        limit = os.path.join("/sys", "fs", "cgroup", parts[2].lstrip("/"),
                             "memory.max")
        try:
            with open(limit, encoding="ascii") as handle:
                text = handle.read().strip()
        except OSError:
            return None
        return int(text) if text.isdigit() else None
    return None


def _memory_ceiling_bytes() -> float:
    """The RSS at which the guard ends this pytest.

    ``SPACR_TEST_MEMORY_GB`` wins when it is set. Otherwise 90% of a kernel
    cap on this process's cgroup when there is one, else the 6 GB default.
    """
    if "SPACR_TEST_MEMORY_GB" in os.environ:
        return _MEMORY_CEILING_GB * 1024 ** 3
    capped = _cgroup_memory_limit()
    if capped:
        return 0.9 * capped
    return _MEMORY_CEILING_GB * 1024 ** 3


def _stop_before_the_machine_does() -> None:
    """End this pytest if its own RSS passes the ceiling."""
    import threading

    if _MEMORY_CEILING_GB <= 0:            # explicitly disabled
        return
    if not hasattr(os, "sysconf"):         # Windows: no page size, no per-process statm to read
        return
    ceiling = _memory_ceiling_bytes()

    def watch() -> None:
        import time
        page = os.sysconf("SC_PAGE_SIZE")
        # Joined rather than interpolated: an f-string splits into the
        # constants "/proc/" and "/statm", and a bare "/statm" reads to
        # test_conftest_hard_codes_no_absolute_path_at_all as a hard-coded
        # absolute path that is not a kernel interface.
        statm = os.path.join("/proc", str(os.getpid()), "statm")
        while True:
            time.sleep(2.0)
            try:
                with open(statm, encoding="ascii") as handle:
                    rss = int(handle.read().split()[1]) * page
            except (OSError, IndexError, ValueError):
                return
            if rss < ceiling:
                continue
            # WRITTEN TO FD 2 DIRECTLY, not through `sys.stderr`. pytest
            # replaces the stream to capture output, and a message written
            # into a capture buffer that is never drained -- because the
            # process is about to end -- is a message nobody reads. Verified:
            # the first version of this guard exited 3 and left an empty log.
            message = (
                f"\n\nspaCR test guard: this pytest reached "
                f"{rss / 1024 ** 3:.1f} GB, over the "
                f"{ceiling / 1024 ** 3:.1f} GB ceiling, and is being ended "
                f"before it takes the machine with it.\n"
                f"Raise it deliberately with SPACR_TEST_MEMORY_GB=<n> if a "
                f"run genuinely needs more.\n\n")
            # FD 2 IS NOT THE TERMINAL WHILE A TEST RUNS: pytest's fd capture
            # has pointed it at a temporary file, so the first serial run of
            # instruction 47 exited 3 with nothing in its log. The capture is
            # suspended first, which gives fd 2 back.
            try:
                if _CAPTURE is not None:
                    _CAPTURE.suspend_global_capture(in_=False)
            except Exception:              # noqa: BLE001 - exiting anyway
                pass
            try:
                os.write(2, message.encode("utf-8", "replace"))
            except OSError:
                pass
            os._exit(3)

    threading.Thread(target=watch, daemon=True,
                     name="spacr-test-memory-guard").start()


_stop_before_the_machine_does()

# A pytest process must never be able to mutate the public GitHub tracker.
#
# ``PYTEST_CURRENT_TEST`` is phase-local: pytest removes it between tests and
# before session teardown.  It is therefore not a process-lifetime safety
# boundary, and it does not reliably reach children launched outside a test
# call phase.  This sentinel is installed while the root conftest is imported,
# before collection, and is inherited by every ordinary subprocess.  Do not
# remove it in a fixture -- fixture teardown was the hole that let real issue
# comments escape in the first place.
os.environ["SPACR_PYTEST_SESSION"] = "1"
# Older tests used this process-wide escape hatch.  A child inherited it and
# could use the developer's real ``gh`` credential, so it is intentionally
# inert now and cleared before any test module is imported.
os.environ.pop("SPACR_ALLOW_GITHUB_WRITES", None)

# A TEST THAT MOVES HOME MOVES IT ON WINDOWS TOO.
#
# Dozens of tests sandbox the user's home with `monkeypatch.setenv("HOME",
# tmp_path)`. On Windows, `Path.home()` and `os.path.expanduser` read
# USERPROFILE and ignore HOME, so those tests read and WROTE the developer's
# real home: a fake 19-byte colony detector landed in the real
# `~/.spacr/models` on 2026-10-20, and cached bioimage.io listings leaked in
# the other direction. Mirroring HOME into USERPROFILE, through the same
# monkeypatch so it is undone with it, gives every such test the sandbox it
# asked for. A test that has already pointed USERPROFILE somewhere of its
# own is left alone.
if os.name == "nt":
    _REAL_USERPROFILE = os.environ.get("USERPROFILE")
    _monkeypatch_setenv = pytest.MonkeyPatch.setenv

    def _setenv_moving_the_windows_home_too(self, name, value, prepend=None):
        _monkeypatch_setenv(self, name, value, prepend)
        if (name == "HOME" and prepend is None
                and os.environ.get("USERPROFILE") == _REAL_USERPROFILE):
            _monkeypatch_setenv(self, "USERPROFILE", str(value))

    pytest.MonkeyPatch.setenv = _setenv_moving_the_windows_home_too


# OFFSCREEN QT ON WINDOWS HAS NO FONTS UNLESS IT IS TOLD WHERE THEY ARE.
#
# The offscreen platform plugin reads fonts through FreeType from
# QT_QPA_FONTDIR (or Qt's own lib/fonts), not from the Windows font service,
# so on Windows its font database is EMPTY: every family falls back to one
# built-in face, "Open Sans", "Segoe UI" and "Arial" render identical pixels,
# and every test that measures ink, colour or growth of text fails or passes
# for the wrong reason (found natively 2026-10-20: 0 families; with the
# system font folder, 174). Linux's offscreen plugin uses fontconfig and
# needs nothing. Set before any QApplication exists, and inherited by every
# child a test starts.
if (os.name == "nt"
        and os.environ.get("QT_QPA_PLATFORM", "offscreen").startswith("offscreen")
        and not os.environ.get("QT_QPA_FONTDIR")):
    _windows_root = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or ""
    _windows_fonts = os.path.join(_windows_root, "Fonts")
    if _windows_root and os.path.isdir(_windows_fonts):
        os.environ["QT_QPA_FONTDIR"] = _windows_fonts
        # FreeType keeps every face it opens as a C stdio stream, and the
        # system font folder holds ~540 files: the C runtime's default
        # ceiling of 512 streams was exhausted, after which numpy could not
        # open a FILE* to write any TIFF ("_fdopen failed") and Qt logged
        # "Failed to create FreeType font engine". One process-wide raise of
        # that ceiling, in the runtime Qt and numpy share.
        try:
            import ctypes

            ctypes.cdll.ucrtbase._setmaxstdio(8192)
        except (OSError, AttributeError):
            pass


# WHERE THE NATIVE QSETTINGS STORE CANNOT BE MOVED, NOTHING MAY USE IT.
#
# The sandbox further down redirects every QSettings format with `setPath`.
# On Linux that moves `QSettings("spacr", "qt")`; on Windows it is the
# registry and on macOS CFPreferences, and neither moves. There the suite
# shared the developer's REAL store: `HKCU\Software\spacr\qt\recent` filled
# with pytest tmp paths, tests that `.clear()` the store to start clean
# erased the developer's preferences, and a value one test wrote failed
# another (found natively on Windows 2026-10-20). So, before spaCR or any
# test module is imported, `QtCore.QSettings` becomes a subclass that builds
# every NativeFormat store as an IniFormat one, which `setPath` does move.
# Asked by probing, not by naming operating systems: on a platform where the
# native store follows `setPath`, nothing is replaced.
def _native_qsettings_follow_set_path() -> bool:
    try:
        from PySide6 import QtCore
    except Exception:
        return True
    # The probe must leave the native path where it found it: the real-store
    # snapshot in pytest_configure reads it, and a probe left pointing at its
    # deleted folder would make that guard watch the wrong file.
    before = QtCore.QSettings("spacr-native-probe", "probe").fileName()
    original = (os.path.dirname(os.path.dirname(before))
                if os.path.isabs(before) and not before.startswith("\\") else None)
    probe = tempfile.mkdtemp(prefix="spacr-qsettings-probe-")
    try:
        QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat,
                                 QtCore.QSettings.UserScope, probe)
        where = QtCore.QSettings("spacr-native-probe", "probe").fileName()
        try:
            return Path(where).resolve().is_relative_to(Path(probe).resolve())
        except (OSError, ValueError):
            return False
    finally:
        if original is not None:
            QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat,
                                     QtCore.QSettings.UserScope, original)
        import shutil as _probe_shutil
        _probe_shutil.rmtree(probe, ignore_errors=True)


if not _native_qsettings_follow_set_path():
    from PySide6 import QtCore as _QtCore

    _NativeQSettings = _QtCore.QSettings

    class _QSettingsThatSetPathMoves(_NativeQSettings):
        """``QSettings`` with every NativeFormat store built as IniFormat."""

        def __init__(self, *args, **kwargs):
            native, ini = _NativeQSettings.NativeFormat, _NativeQSettings.IniFormat
            if args and isinstance(args[0], str) and not (
                    len(args) > 1 and isinstance(args[1], _NativeQSettings.Format)):
                args = (ini, _NativeQSettings.UserScope) + args
            elif args and isinstance(args[0], _NativeQSettings.Scope):
                args = (ini,) + args
            elif args and args[0] == native and len(args) > 2:
                args = (ini,) + args[1:]
            elif (not args or isinstance(args[0], _QtCore.QObject)) and not kwargs \
                    and _NativeQSettings.defaultFormat() == native:
                app = _QtCore.QCoreApplication
                args = (ini, _NativeQSettings.UserScope, app.organizationName(),
                        app.applicationName()) + args
            super().__init__(*args, **kwargs)

    _QtCore.QSettings = _QSettingsThatSetPathMoves

# Make the in-tree spacr importable without an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Headless matplotlib for CI / test runs.
os.environ.setdefault("MPLBACKEND", "Agg")

# THE SUITE DOES NOT WRITE INTO THE USER'S OWN LOG.
#
# `spacr.logging_util` logs to ~/.spacr/logs/spacr.log, and running the tests
# filled that file with tracebacks the tests THREW ON PURPOSE --
# ConnectionError("no dns"), MemoryError("the merged array will not fit"),
# ValueError("unreadable names") -- interleaved with real pipeline output.
#
# That is not untidiness. On 2026-09-01 a Measure run failed one field of
# fifty-two and its message said the traceback was in that log; finding it
# meant reading past a screenful of deliberate test failures, and a user
# reading their own crash report has no way to tell which lines are theirs.
#
# Set here, at import, rather than in a fixture: `log_dir()` is read the first
# time anything configures logging, which can happen while a test module is
# being imported -- before any fixture has run.
#
# One folder per session, not one shared path: crash-recovery code replays
# the native crashes it finds in spacr-crash.log, so a fixed
# $TMPDIR/spacr-test-logs that every run appended to handed the segfaults of
# earlier runs to later ones -- on an Apple M2 every test_700 error-dispatch
# case sent a second report, a "NativeCrash" from a previous run's worker.
# xdist workers inherit the controller's folder, and only the process that
# made it removes it.
if "SPACR_LOG_DIR" not in os.environ:
    os.environ["SPACR_LOG_DIR"] = tempfile.mkdtemp(prefix="spacr-test-logs-")
    import atexit as _logs_atexit
    import shutil as _logs_shutil

    _logs_atexit.register(_logs_shutil.rmtree, os.environ["SPACR_LOG_DIR"], True)

# ---------------------------------------------------------------------------
# Pre-empt display-touching imports. Three packages open the X display at
# IMPORT time and throw Xlib.error.DisplayConnectionError in a display-less
# subprocess run:
#   * mouseinfo (transitive via pyautogui)
#   * pyautogui itself (Linux backend probes the display)
#   * screeninfo.get_monitors
# The spacr modules that pulled them in at module load -- gui.py,
# gui_utils.py, gui_elements.py -- are deleted, so nothing spaCR ships
# reaches them now. The stubs stay because a test module, or a dependency
# one of them imports, can still name any of the three, and a no-op module
# is cheaper than an import that has to be guarded at every call site.
# ---------------------------------------------------------------------------
import types as _types


def _install_gui_stubs():
    def _no_op(*args, **kwargs):
        return None

    if "mouseinfo" not in sys.modules:
        mi = _types.ModuleType("mouseinfo")
        mi.position = lambda: (0, 0)
        mi.size = lambda: (0, 0)
        mi.MOUSE_LEFT = mi.MOUSE_RIGHT = mi.MOUSE_MIDDLE = None
        mi.PRIMARY = "primary"
        mi._display = None
        class MouseInfoException(Exception):  # noqa: N801 - upstream name
            pass
        mi.MouseInfoException = MouseInfoException
        sys.modules["mouseinfo"] = mi

    if "pyautogui" not in sys.modules:
        try:
            import pyautogui  # noqa: F401 - real import if available
        except Exception:
            pa = _types.ModuleType("pyautogui")
            for name in ("position", "size", "click", "moveTo", "moveRel",
                         "typewrite", "hotkey", "press", "screenshot",
                         "onScreen", "keyDown", "keyUp"):
                setattr(pa, name, _no_op)
            pa.FAILSAFE = True
            pa.PAUSE = 0.0
            sys.modules["pyautogui"] = pa

    if "screeninfo" not in sys.modules:
        try:
            import screeninfo  # noqa: F401
            # Verify get_monitors works; if not, patch it.
            try:
                screeninfo.get_monitors()
            except Exception:
                _fake = _types.SimpleNamespace(x=0, y=0, width=1920, height=1080,
                                               name="stub", is_primary=True)
                screeninfo.get_monitors = lambda: [_fake]
        except Exception:
            si = _types.ModuleType("screeninfo")
            _fake = _types.SimpleNamespace(x=0, y=0, width=1920, height=1080,
                                           name="stub", is_primary=True)
            si.get_monitors = lambda: [_fake]
            sys.modules["screeninfo"] = si


_install_gui_stubs()

# Fail collection if Python resolved ``spacr`` from another checkout.  The
# assertion is intentionally based on this file's location so it works in a
# developer clone, a git worktree, and GitHub Actions alike.
import spacr as _spacr_under_test

_EXPECTED_PACKAGE_ROOT = (_REPO_ROOT / "spacr").resolve()
_IMPORTED_PACKAGE_ROOT = Path(_spacr_under_test.__file__).resolve().parent
if _IMPORTED_PACKAGE_ROOT != _EXPECTED_PACKAGE_ROOT:
    raise RuntimeError(
        "pytest imported spaCR from the wrong checkout: "
        f"{_IMPORTED_PACKAGE_ROOT} (expected {_EXPECTED_PACKAGE_ROOT})"
    )


# ---------------------------------------------------------------------------
# QSettings sandbox
#
# `QSettings("spacr", "qt")` — the two-argument constructor every spacr Qt
# module uses — is built with `QSettings::NativeFormat`, ALWAYS. It ignores
# `QSettings.setDefaultFormat(IniFormat)`, so the redirect that several test
# modules reach for
#
#     QSettings.setDefaultFormat(QSettings.IniFormat)
#     QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, tmp_path)
#
# isolates nothing at all: the object still resolves to the developer's real
# `~/.config/spacr/qt.conf`, and the `.clear()` those fixtures follow it with
# DELETES THE USER'S PREFERENCES — 53 times in one full run. The same hole let
# `spacr.qt.prefs` write pytest tmp paths into the real
# `~/.config/Olafsson Lab/spaCR.conf`, where a later test could read them back:
# cross-test pollution AND collateral damage from one bug.
#
# The fix is to redirect every (format, scope) pair, including NativeFormat,
# at a throwaway sandbox before a single test module is imported, and then to
# re-point it at a PER-TEST directory so no two tests ever share a store. A
# teardown guard fails the offending test loudly if its QSettings ever
# resolved outside the sandbox or the pytest temp tree.
# ---------------------------------------------------------------------------

import atexit as _atexit
import faulthandler as _faulthandler
import hashlib as _hashlib
import shutil as _shutil
import threading as _threading

#: Throwaway root that stands in for the user's config directory.
# RESOLVED, and that is the whole fix for macOS and Windows.
# `_inside_allowed_root` resolves the path it is checking, so the roots it
# checks against have to be resolved too or they can never match. On macOS
# `tempfile.mkdtemp()` returns `/var/folders/...` and `/var` is a symlink to
# `/private/var`, so the probe resolved to `/private/var/...` and compared
# against `/var/...`; on Windows the same thing happens with 8.3 short names
# (`RUNNER~1`). Both platforms reported "QSettings escaped the test sandbox"
# for settings that were sitting inside it. Linux never saw it because
# nothing there is a symlink.
_QSETTINGS_SANDBOX = Path(
    tempfile.mkdtemp(prefix="spacr-qsettings-")).resolve()
_atexit.register(_shutil.rmtree, str(_QSETTINGS_SANDBOX), True)

#: `(exists, size, mtime_ns)` for the real files a leak would damage, taken
#: once before the redirect goes in. Empty when PySide6 is not installed.
_QSETTINGS_REAL_STATE: dict = {}

#: Directories a QSettings file is allowed to resolve under. The sandbox plus
#: pytest's own basetemp, because a test module may legitimately point its own
#: settings at its ``tmp_path``.
_QSETTINGS_ALLOWED_ROOTS: list = [_QSETTINGS_SANDBOX]

_QSETTINGS_ACTIVE = False

#: Whether `setPath` actually moves the two-argument constructor on this
#: platform. False on macOS and Windows -- see `_install_qsettings_sandbox`.
_QSETTINGS_PATHS_REDIRECTABLE = True


def _qsettings_module():
    """Return ``PySide6.QtCore.QSettings``, or None when PySide6 is absent."""
    try:
        from PySide6.QtCore import QSettings
    except Exception:
        return None
    return QSettings


def _redirect_qsettings(target) -> None:
    """Point every QSettings (format, scope) pair at ``target``.

    NativeFormat is the one that matters — it is what the two-argument
    constructor uses — but all four combinations are redirected so no
    constructor spelling can escape.
    """
    settings = _qsettings_module()
    if settings is None:
        return
    # NOTE, because this is the second time it has been "fixed" wrongly:
    # `setDefaultFormat(IniFormat)` does NOT help. The block at the top of
    # this section already says why -- `QSettings(org, app)` is built with
    # NativeFormat ALWAYS and ignores the default format. Adding that call
    # here changed nothing on macOS and cost a CI round to find out.
    # ASK FOR EACH NAME RATHER THAN READING IT. This helper is autouse and
    # runs at the teardown of EVERY test, including one that has monkeypatched
    # `QtCore.QSettings` with a stand-in -- and teardown order puts this
    # before `monkeypatch` undoes it, so the stand-in is what arrives here.
    # `test_cov_1_generators_common.py::test_owning_the_process_redirects_
    # settings_before_the_app_exists` has a stub with `UserScope` and no
    # `SystemScope`, and the AttributeError came out as a teardown ERROR
    # against a test that passed.
    formats = [getattr(settings, name, None)
               for name in ("NativeFormat", "IniFormat")]
    scopes = [getattr(settings, name, None)
              for name in ("UserScope", "SystemScope")]
    for fmt in [value for value in formats if value is not None]:
        for scope in [value for value in scopes if value is not None]:
            settings.setPath(fmt, scope, str(target))


def _qsettings_probe_paths() -> list:
    """Where the org/app pairs spacr uses would land right now."""
    settings = _qsettings_module()
    if settings is None:
        return []
    pairs = (("spacr", "qt"), ("Olafsson Lab", "spaCR"))
    out = []
    for org, app in pairs:
        try:
            out.append(settings(org, app).fileName())
        except Exception:
            continue
    return out


def _stat_signature(path) -> tuple:
    try:
        info = os.stat(path)
    except OSError:
        return (False, 0, 0)
    return (True, info.st_size, info.st_mtime_ns)


#: Longest text a parametrize value may put into a test id verbatim.
_MAX_PARAM_ID_CHARS = 64


def pytest_make_parametrize_id(config, val, argname):
    """Keep a long text or bytes parameter out of the test id.

    A test parametrized with ``'x' * (1024 * 1024 + 1)`` got a one-megabyte
    node id. pytest-xdist ships that id between the controller and the
    worker for every report and the terminal writes it twice, and on CI
    (run 37245630937) each such test held its shard for 40-65 minutes
    *outside* the test body, where pytest-timeout cannot see it. Four
    shards sat "in progress" for hours. A long value is now named by its
    head, its length and a digest, which stays unique and readable.
    """
    if isinstance(val, (str, bytes)) and len(val) > _MAX_PARAM_ID_CHARS:
        import hashlib

        raw = val if isinstance(val, bytes) else val.encode("utf-8", "surrogatepass")
        head = val[:24]
        head = (head.decode("ascii", "backslashreplace")
                if isinstance(head, bytes)
                else head.encode("unicode_escape").decode("ascii"))
        return f"{head}...[{len(val)}:{hashlib.sha1(raw).hexdigest()[:10]}]"
    return None


#: Plugin name for the collection-node canonicaliser defined further down.
_ONE_NODE_PER_DIRECTORY = "spacr-one-node-per-directory"


#: Where a macOS run keeps the user's real spaCR preference domains while it
#: runs. Stable rather than temporary, so a run that is killed before it can
#: put them back is undone by the next one.
_MAC_PREFS_BACKUP = Path.home() / ".spacr" / "test-preferences-backup"


def _mac_preference_domains() -> list:
    """The CFPreferences domains spaCR's two stores use for a real user.

    Named rather than asked: inside this process every QSettings, explicit
    NativeFormat included, already resolves to the sandbox's INI files, so
    only a subprocess a test starts -- the app itself, with HOME and
    XDG_CONFIG_HOME moved, neither of which CFPreferences reads -- reaches
    these. They are what ``QSettings("spacr", "qt")`` and
    ``QSettings("Olafsson Lab", "spaCR")`` are on macOS.
    """
    return ["com.spacr.qt", "com.olafsson-lab." + "Spa" + "CR"]  # the old name, as on disk


#: Run detached by :func:`_set_mac_preferences_aside`: wait for the pytest
#: process to be gone, then do what :func:`_restore_mac_preferences` does.
#: Outside the process because spaCR's own exit-time writes (the main window
#: clearing ``session/drafts`` as it closes) land after any atexit handler here.
_RESTORE_WHEN_DONE = r"""
import os, subprocess, sys, time
from pathlib import Path
pid, folder = int(sys.argv[1]), Path(sys.argv[2])
while True:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    except PermissionError:
        pass
    time.sleep(0.5)
for backup in sorted(folder.glob("*.plist")):
    subprocess.run(["defaults", "delete", backup.stem], capture_output=True)
    if backup.stat().st_size:
        subprocess.run(["defaults", "import", backup.stem, str(backup)],
                       capture_output=True)
    backup.unlink()
"""


def _restore_mac_preferences() -> None:
    """Put back every domain a macOS run set aside, then drop its backup.

    An empty backup marks a domain that did not exist before the run, so
    whatever the run left in it is deleted rather than kept.
    """
    import subprocess

    for backup in sorted(_MAC_PREFS_BACKUP.glob("*.plist")):
        subprocess.run(["defaults", "delete", backup.stem], capture_output=True)
        if backup.stat().st_size:
            subprocess.run(["defaults", "import", backup.stem, str(backup)],
                           capture_output=True)
        backup.unlink()


def _set_mac_preferences_aside() -> None:
    """Start a macOS run on empty spaCR preferences and restore them at exit.

    On macOS the two-argument ``QSettings(org, app)`` is CFPreferences, which
    ``setPath`` cannot move, and the app a test starts in a subprocess wrote
    the user's real ``~/Library/Preferences/com.spacr.qt.plist``
    (found 2026-10-24 on an Apple M2: a first-run layout measured on the
    800x800 offscreen screen, written into the user's own store). Each domain
    is exported with ``defaults``, cleared for the run, and imported back by a detached
    process once this one has exited; the backup is kept where the next run
    finds it, so even a killed run loses nothing. Only the controlling process does this: xdist workers
    start after it has, and finish before it restores.
    """
    import subprocess

    if (sys.platform != "darwin" or os.environ.get("PYTEST_XDIST_WORKER")
            or os.environ.get("SPACR_TEST_KEEP_REAL_CONFIG")):
        return
    _restore_mac_preferences()
    _MAC_PREFS_BACKUP.mkdir(parents=True, exist_ok=True)
    for domain in _mac_preference_domains():
        backup = _MAC_PREFS_BACKUP / f"{domain}.plist"
        exported = subprocess.run(["defaults", "export", domain, str(backup)],
                                  capture_output=True)
        if exported.returncode != 0 or not backup.exists():
            backup.write_bytes(b"")
        subprocess.run(["defaults", "delete", domain], capture_output=True)
    subprocess.Popen([sys.executable, "-I", "-c", _RESTORE_WHEN_DONE,
                      str(os.getpid()), str(_MAC_PREFS_BACKUP)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def _guard_pytest_logging_capture(config):
    """Serialize capture entry with ordinary concurrent logger registration."""
    import functools
    import logging
    from _pytest.logging import catching_logs

    if "attached_loggers" not in getattr(catching_logs, "__slots__", ()):
        return
    original_enter = catching_logs.__enter__

    @functools.wraps(original_enter)
    def enter(capture):
        with logging._lock:
            return original_enter(capture)

    patch = pytest.MonkeyPatch()
    patch.setattr(catching_logs, "__enter__", enter)
    config.add_cleanup(patch.undo)


class _ExposedAlready:
    """What ``qtbot.waitExposed`` returns for a widget that is already shown.

    The wait has already happened by the time this exists, so leaving it
    unused (a bare call) and entering it (a ``with`` block) both mean the
    window was exposed.
    """

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None


def _make_bare_wait_exposed_wait(config):
    """Make ``qtbot.waitExposed(widget)`` after ``show()`` really wait.

    pytest-qt returns a context manager that waits only when its ``with``
    block exits, so the bare ``widget.show(); qtbot.waitExposed(widget)``
    calls in this suite -- over five hundred -- waited for nothing.
    Offscreen exposes a window the moment it is shown and hid that; on an X
    display with a window manager the tests went on to repaint or drag a
    window that was not yet mapped (native serial run 41211648688).

    For a widget that is already visible the wait now happens at the call,
    with the same timeout and the same ``TimeoutError`` pytest-qt raises,
    and what is returned is a harmless context manager. A widget that is not
    shown yet gets pytest-qt's own context manager unchanged, so
    ``with qtbot.waitExposed(w): w.show()`` keeps its meaning.
    """
    import functools

    try:
        from pytestqt.qtbot import QtBot
    except ImportError:
        return
    original = QtBot.waitExposed
    if getattr(original, "_spacr_waits_when_shown", False):
        return

    @functools.wraps(original)
    def wait_exposed(self, widget, *, timeout=5000):
        __tracebackhide__ = True
        waiting = original(self, widget, timeout=timeout)
        if not widget.isVisible():
            return waiting
        waiting.__exit__(None, None, None)
        return _ExposedAlready()

    wait_exposed._spacr_waits_when_shown = True
    patch = pytest.MonkeyPatch()
    patch.setattr(QtBot, "waitExposed", wait_exposed)
    config.add_cleanup(patch.undo)


def pytest_configure(config):
    """Sandbox QSettings, and pin one collection node per directory.

    Collection imports test modules, and a module-level ``QSettings(...)``
    would otherwise hit the real store, so this runs in ``pytest_configure``
    rather than in a fixture. The directory-node plugin is registered here
    for the same reason -- it has to be in place before the first directory
    is collected, and a conftest hook only reaches nodes at or below its own
    directory, which is one level too late to keep ``tests`` itself stable.
    """
    global _CAPTURE
    _guard_pytest_logging_capture(config)
    _make_bare_wait_exposed_wait(config)
    _CAPTURE = config.pluginmanager.getplugin("capturemanager")
    # SettingWithCopyWarning, ONLY WHERE IT STILL EXISTS. Writing through a
    # slice is a real bug and this suite promotes it to an error -- but
    # pandas 3 DELETED the class, because copy-on-write made the warning
    # unnecessary, and a `filterwarnings` line in pytest.ini naming a class
    # that is gone is an AttributeError during collection: the whole suite
    # fails to start, before a single test runs. Registered here instead, so
    # the guard holds on pandas 2 and simply does not apply on pandas 3,
    # where the fault it guards against cannot happen.
    try:
        from pandas.errors import SettingWithCopyWarning
    except ImportError:
        pass
    else:
        config.addinivalue_line(
            "filterwarnings", "error::pandas.errors.SettingWithCopyWarning")

    if not config.pluginmanager.has_plugin(_ONE_NODE_PER_DIRECTORY):
        config.pluginmanager.register(_OneNodePerDirectory(),
                                      _ONE_NODE_PER_DIRECTORY)

    # Before collection: a module that builds a screen at import time must
    # not pin into the real `~/.local/state`. Each test then gets its own
    # file from `_isolated_chaining_pin_store`.
    os.environ[_PIN_STATE_ENV] = str(_PIN_SANDBOX / "session" / "pins.json")

    # And rendering a sound set must not fill the real `~/.spacr/sounds`
    # with WAVs. The three sound test files each point the cache somewhere
    # of their own and none of them has ever written there -- but the
    # fallback in `sound_synth.sound_cache_root` is `Path.home()`, so the
    # first test that builds a SoundEngine without saying where would, and
    # the sandbox in `_isolated_dot_spacr_store` covers the run journal and
    # the plate queue only. An environment variable rather than a
    # monkeypatched resolver: `sound_cache_root` re-reads it on every call,
    # it survives a run that is killed before any teardown, and it reaches
    # the subprocess in `test_sound_is_silent_until_asked`, which a patched
    # attribute would not.
    os.environ[_SOUND_CACHE_ENV] = str(_DOT_SPACR_SANDBOX / "sounds")

    # Item 700: anonymised error reports and the hosted AI provider post to
    # spaCR's relay. No test may reach it: `SPACR_NO_NETWORK` turns both off
    # for the whole run, child processes included, and
    # `_isolated_dot_spacr_store` also replaces the transport. A test of
    # either feature deletes the variable and installs its own fake.
    os.environ["SPACR_NO_NETWORK"] = "1"

    global _QSETTINGS_ACTIVE
    if _qsettings_module() is None:
        return
    _set_mac_preferences_aside()
    # Snapshot the real files FIRST — the guard compares against this.
    for real in _qsettings_probe_paths():
        _QSETTINGS_REAL_STATE[real] = _stat_signature(real)
        parent = os.path.dirname(real)
        _QSETTINGS_REAL_STATE[parent] = _stat_signature(parent)
    _redirect_qsettings(_QSETTINGS_SANDBOX)
    _QSETTINGS_ACTIVE = True
    # Can NativeFormat be redirected on this platform at all? Asked by
    # trying it rather than by naming operating systems, because the answer
    # is a property of the Qt backend and not of the OS badge.
    #
    # On Linux NativeFormat IS IniFormat and `setPath` moves it. On macOS it
    # is CFPreferences -- a plist under ~/Library/Preferences -- and on
    # Windows it is the registry; neither is a directory, so nothing can
    # move them and the probe below resolves to
    # `/Users/runner/Library/Preferences/com.spacr.qt.plist` or
    # `\HKEY_CURRENT_USER\Software\spacr\qt` however the sandbox is set.
    #
    # Where it cannot be redirected, the "did the path stay inside the
    # sandbox" check is structurally unanswerable and is turned off. The
    # check that MATTERS is kept on every platform: whether the real store
    # was modified. That is the actual harm -- deleting a developer's
    # preferences -- and `_QSETTINGS_REAL_STATE` detects it directly rather
    # than by inference from a path.
    global _QSETTINGS_PATHS_REDIRECTABLE
    probes = _qsettings_probe_paths()
    _QSETTINGS_PATHS_REDIRECTABLE = bool(probes) and all(
        _inside_allowed_root(p) for p in probes)

    try:
        basetemp = config._tmp_path_factory.getbasetemp()
    except Exception:
        basetemp = None
    if basetemp is not None:
        _QSETTINGS_ALLOWED_ROOTS.append(Path(str(basetemp)).resolve())
    # pytest's basetemp lives under a per-user root that also holds the
    # previous runs' directories; allow the whole tree so a module fixture
    # pointing at its own tmp_path is fine.
    _QSETTINGS_ALLOWED_ROOTS.append(
        Path(tempfile.gettempdir()).resolve() / f"pytest-of-{_current_user()}")


def _current_user() -> str:
    for key in ("USER", "USERNAME", "LOGNAME"):
        value = os.environ.get(key)
        if value:
            return value
    try:
        import getpass
        return getpass.getuser()
    except Exception:
        return "unknown"


def _inside_allowed_root(path) -> bool:
    """Whether ``path`` is under a directory the sandbox permits.

    AN UNRESOLVABLE PATH IS NOT EVIDENCE OF ESCAPE, and treating it as
    such is what made three tests in tests/test_doctor.py error at
    teardown while doing nothing wrong. Each of them patches
    ``Path.resolve`` to raise -- that IS their subject, the doctor giving
    up on a path it cannot resolve -- and `resolve` is a method on the
    class, so the patch is process-global while it stands. This function
    then could not resolve the sandbox's own file, returned False, and
    the fixture reported a leak whose "escaped" paths were plainly inside
    the sandbox.

    So the raw path is checked as well as the resolved one. `resolve` is
    still tried first and still matters -- it is what catches a symlinked
    temporary directory on macOS and Windows, which is why it is here --
    but a path that is already literally under an allowed root needs no
    resolving to be judged safe.
    """
    candidates = []
    try:
        candidates.append(Path(path).resolve())
    except Exception:                                        # noqa: BLE001
        pass
    candidates.append(Path(path))
    for candidate in candidates:
        for root in _QSETTINGS_ALLOWED_ROOTS:
            try:
                candidate.relative_to(root)
                return True
            except ValueError:
                continue
    return False


@pytest.fixture(scope="session")
def qapp(qapp):
    """Give pytest-qt the same GUI-thread collector as normal app startup."""
    from spacr.qt import gc_policy

    gc_policy.install(qapp)
    yield qapp
    gc_policy.uninstall()


_PENDING_GUI_SCALE = None


@pytest.fixture
def project_moves_on(monkeypatch):
    """Let ``spacr store reorganize --apply`` move a project; it is switched off in 1.6.0.2."""
    from spacr import project_layout

    monkeypatch.setattr(project_layout, "_MOVE_SWITCHED_ON", True)


@pytest.fixture(autouse=True)
def _the_gui_scale_is_left_as_it_was_found():
    """Put the live GUI scale back the way the test found it, for every test.

    A Preferences Save applies the GUI scale the dialog shows with
    ``gui_scale.set_gui_scale_live``, which is process-wide and installs the
    scaling layer. With a sandboxed preference store the dialog shows the
    screen default, 90 % on the offscreen test screen, so
    ``test_ten_night_themes::test_save_writes_what_the_dialog_shows`` left
    every later test drawing at 0.9: ``test_one_close_mark`` then measured
    20 px close targets against its 22 px floor.

    It lives here rather than in ``tests/qt/conftest.py`` because the leak
    crosses directories: the last ``tests/qt`` test in a worker left 0.9 for
    ``tests/test_the_pane_heights_survive_a_restart.py``, whose restored
    splitter sizes came back at exactly 0.9 times the saved ones.

    Restored at the next test's SETUP, after delivering the deletions
    earlier tests already requested, because a scale change visits every
    live widget and at teardown some are part-way through being destroyed.
    Free for tests that never touched Qt: nothing is imported unless
    ``spacr.qt.gui_scale`` already is.
    """
    global _PENDING_GUI_SCALE

    gui_scale = sys.modules.get("spacr.qt.gui_scale")
    if gui_scale is not None and _PENDING_GUI_SCALE is not None:
        widgets = sys.modules.get("PySide6.QtWidgets")
        app = widgets.QApplication.instance() if widgets is not None else None
        if app is not None:
            from PySide6.QtCore import QEvent

            widgets.QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        gui_scale.set_gui_scale_live(_PENDING_GUI_SCALE)
        _PENDING_GUI_SCALE = None
    original = gui_scale.current_scale() if gui_scale is not None else 1.0
    yield
    gui_scale = sys.modules.get("spacr.qt.gui_scale")
    if gui_scale is not None and abs(gui_scale.current_scale() - original) > 1e-9:
        _PENDING_GUI_SCALE = original


@pytest.fixture(autouse=True)
def _the_widget_tree_does_not_outgrow_the_session(_isolated_qsettings_store):
    """Deliver owner-requested Qt deletions for every Qt test boundary.

    ``tests/qt/conftest.py`` already delivers pending ``deleteLater`` calls
    at each test boundary — but a conftest
    only reaches its own directory, and the ``qt`` marker is much wider than
    that directory. Well over a hundred modules directly under ``tests/``
    carry ``@pytest.mark.qt``, build real widgets, and ran with none of that
    housekeeping, so their widgets accumulated for the whole job.

    That is what a Qt shard ends holding. Measured over thirty of those
    modules in one process, 330 tests:

        without this    peak 5,945 top-level windows / 39,713 widgets,
                        3,161 windows still standing at the end
        with it         peak   797 top-level windows /  5,709 widgets,
                          158 windows still standing at the end

    The cost of carrying that tree is paid by every test after it, because a
    palette or style change visits every live widget — and at the end it is
    paid once more by the process, which destroys the tree one object at a
    time before it can print a summary.

    Free for tests that are not Qt tests at all. PySide6 is never imported
    here: a run that has not already loaded it has no widgets to flush, so
    the fixture reads one entry in ``sys.modules`` and yields.

    Nothing is reached across. ``sendPostedEvents`` delivers only deletions
    their owners already requested, at SETUP where the previous test's
    teardown is complete. Do not run a FULL ``gc.collect`` here: a wrapper
    can be unreachable while its C++ QThread is still running, and CI proved
    that collecting such a live Qt heap can segfault inside ``gc.collect``.
    Qt objects must instead be registered with ``qtbot`` or explicitly call
    ``deleteLater``; this boundary only completes that ownership protocol.

    WHAT IT DOES RUN is one tick of :func:`spacr.qt.gc_policy.collect_once`
    -- the GUI-thread collector the application runs every second, with
    CPython's own thresholds, at most one generation per tick. The
    ``qapp`` fixture installs that policy, and installing it turns
    automatic collection OFF; the application's event loop then ticks it
    once a second, but a test suite spins its loop for milliseconds at a
    time, so in a serial ``pytest tests/qt`` the tick almost never came and
    no reference cycle was ever freed. A parentless widget owned by its
    Python wrapper lives exactly as long as that wrapper, so every settings
    editor, menu and frame caught in a cycle stayed a LIVE top-level
    window: 460 of them, 9,162 widgets, by a third of the way through the
    suite, every one restyled by each theme change and each preferences
    save. That is what took the serial run past its memory ceiling
    (features/new/47). One tick per test boundary is the application's
    own cadence, measured in tests instead of seconds.

    No additional full sweep is forced at a fixed test count. Reference
    cycles follow the application's thresholds; persistent widget trees
    must be fixed at their owners rather than by collecting live wrappers
    more aggressively in the test harness.

    Ordered behind the QSettings sandbox, and depending on it by name rather
    than by where it sits in this file, because destroying a widget can run
    a ``closeEvent`` that writes a preference. Whatever those writes land in
    has to be a sandbox already.
    """
    module = sys.modules.get("PySide6.QtWidgets")
    if module is not None:
        try:
            from PySide6.QtCore import QEvent

            app = module.QApplication.instance()
            if app is not None:
                from spacr.qt import gc_policy

                gc_policy.install(app)
                module.QApplication.sendPostedEvents(
                    None, QEvent.DeferredDelete)
                if gc_policy.is_installed():
                    gc_policy.collect_once()
        except Exception:                                        # noqa: BLE001
            pass
    yield


def _application_policies(app=None):
    """The application-wide spaCR policies on the running QApplication.

    :param app: the application to read, when the caller already holds it.
        Otherwise it is asked of whatever ``sys.modules`` holds as
        ``PySide6.QtWidgets``.
    :returns: ``(app, {"glass": ..., "tooltips": ..., "cursor": ...})``, or
        ``None`` when no Qt application is running or none can be asked
        for. Nothing is imported: a policy whose module was never loaded
        cannot be on.

    Asking can raise. This runs at teardown, and a test that monkeypatches
    ``sys.modules["PySide6.QtWidgets"]`` with a stand-in whose
    ``QApplication.instance()`` raises (``test_cov_r5_resource_cleanup``
    does, on purpose) still has it patched here whenever an earlier autouse
    fixture instantiated the shared ``monkeypatch``, since that is undone
    after this fixture's teardown. 2026-09-26: that raise surfaced as a
    teardown ERROR in CI run 36276973443.
    """
    if app is None:
        module = sys.modules.get("PySide6.QtWidgets")
        if module is None:
            return None
        try:
            app = module.QApplication.instance()
        except Exception:                                        # noqa: BLE001
            return None
    if app is None:
        return None
    glass = sys.modules.get("spacr.qt.widgets.glass")
    tips = sys.modules.get("spacr.qt.tooltip_policy")
    return app, {
        "glass": getattr(glass, "_INSTALLED", None),
        "tooltips": getattr(tips, "_filter", None),
        "cursor": getattr(app, "_spacr_cursor_policy", None),
    }


def _take_off_the_policies_put_on_since(before) -> None:
    """Remove each application-wide policy that was not on at ``before``.

    :param before: what :func:`_application_policies` said at setup.
    """
    now = _application_policies()
    if now is None and before is not None:
        try:
            now = _application_policies(before[0])
        except RuntimeError:
            return
    if now is None:
        return
    app, after = now
    was = before[1] if before is not None else {}
    try:
        if after["glass"] is not None and was.get("glass") is None:
            sys.modules["spacr.qt.widgets.glass"].uninstall_glass_everywhere(
                app)
        if after["tooltips"] is not None and was.get("tooltips") is None:
            sys.modules["spacr.qt.tooltip_policy"].uninstall_tooltip_policy(
                app)
        policy = after["cursor"]
        if policy is not None and was.get("cursor") is None:
            from spacr.qt.gil_priority import _stop_watching_application_events

            _stop_watching_application_events(app, policy)
            app._spacr_cursor_policy = None
            policy.deleteLater()
    except RuntimeError:
        pass


@pytest.fixture(autouse=True, scope="module")
def _no_module_leaves_an_application_policy_on():
    """The module-scoped half of the fixture below.

    A module-scoped fixture that installs the glass sweep for a whole file
    takes the sweep off at the end but not the cursor policy the sweep put
    on with it, and nothing takes off the tooltip policy that applying the
    preferences installs.
    """
    before = _application_policies()
    yield
    _take_off_the_policies_put_on_since(before)


@pytest.fixture(autouse=True)
def _no_test_leaves_an_application_policy_on():
    """Take off the glass, tooltip and cursor policies a test put on.

    Each is RIGHT FOR THE APPLICATION AND WRONG FOR THE NEXT TEST. The glass
    sweep dresses every dialog on its first polish, the tooltip policy takes
    every ``ToolTip`` event to show the tip itself after a delay, and the
    cursor policy turns every cursor a widget sets back into the arrow. Left
    on by one test they decide what every later test in that process sees,
    and which test that is depends on how xdist shared out the files.

    Measured on 2026-09-26 (item 43), on a CI order replayed locally, with
    and without 284's event hub: `test_ambient_motion.py` (applying the
    preferences) left the tooltip policy on and
    `test_cov_w2_6_shortcuts.py::test_a_parentless_caller_gets_a_dialog_
    rather_than_an_overlay` (the workflow diagram) left the glass sweep and
    the cursor policy on; a native tooltip then never fired in
    `test_setting_tooltip_footer.py` and the column headings of
    `test_the_measurements_columns_say_what_they_control.py` came back as
    arrows. The same three decided `test_console_ui.py`'s resize handle
    cursor and whether `test_the_features_window_wears_spacrs_dress.py`
    found an undressed dialog.

    A policy that was already on when the test began is left alone, so a
    module-scoped fixture that installs one for its file keeps it.
    """
    before = _application_policies()
    yield
    _take_off_the_policies_put_on_since(before)


_REPO_ROOT_FILES = (".coveragerc", "pyproject.toml", "setup.cfg")
_CWD_BEFORE = pytest.StashKey[tuple]()


def _remember_the_working_directory(item):
    """Remember the working directory and the repo-root files before a test."""
    root = Path(__file__).resolve().parent.parent
    item.stash[_CWD_BEFORE] = (
        os.getcwd(), [n for n in _REPO_ROOT_FILES if (root / n).exists()])


def _no_test_leaves_the_working_directory_or_repo_root_files_changed(item):
    """Fail a test that leaves the cwd moved or a tracked repo-root file gone.

    Called from ``pytest_runtest_teardown`` AFTER every fixture has been torn
    down, because ``monkeypatch.chdir`` is only undone then; a fixture would
    report every such test as a leak. The cwd is restored before failing so
    one offender does not cascade into later tests. A leaked ``os.chdir``
    breaks every later relative-path test in the same worker, and a cleanup
    run in the wrong cwd can delete ``.coveragerc``.
    SPACR_CWD_GUARD_LOG, when set to a file, appends offenders there and
    only reports (survey mode).
    """
    saved = item.stash.get(_CWD_BEFORE, None)
    if saved is None:
        return
    before, present = saved
    root = Path(__file__).resolve().parent.parent
    problems = []
    try:
        after = os.getcwd()
    except FileNotFoundError:
        after = "<deleted directory>"
    if after != before:
        problems.append(f"working directory changed from {before} to {after}")
        os.chdir(before)
    missing = [n for n in present if not (root / n).exists()]
    if missing:
        problems.append(f"repo-root files missing after the test: {missing}")
    if problems:
        log = os.environ.get("SPACR_CWD_GUARD_LOG")
        if log:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"{item.nodeid}\t{'; '.join(problems)}\n")
        else:
            raise AssertionError("; ".join(problems))


@pytest.fixture(autouse=True)
def _no_provider_stream_outlives_a_test():
    """End any AI provider subprocess a test leaves being read.

    The reader thread BLOCKS on the child's stdout, so it does not notice a
    flag; only ending the child lets that read return. A thread still
    blocked when the session's collection pass runs takes the whole process
    with it -- Qt aborts as soon as the running QThread's wrapper is
    collected, and an abort kills every remaining test in the run, not one.

    Each file passed on its own, which is exactly why this belongs here: the
    leak and the collection that turns it fatal were in different files.
    """
    yield
    try:
        from spacr.qt.ai.providers import terminate_all_streams
    except Exception:                                            # noqa: BLE001
        return
    try:
        terminate_all_streams()
    except Exception:                                            # noqa: BLE001
        pass


@pytest.fixture(autouse=True)
def _no_test_finds_the_machines_vs_code_codex(monkeypatch, tmp_path_factory):
    """Hide the developer's VS Code ChatGPT extension from the Codex lookup.

    The Codex provider also runs the ``codex`` binary bundled with that
    extension (2026-11-18). Without this a test of "codex is not installed"
    passes or fails depending on what the machine running it has installed.
    A test of the lookup itself passes its own ``home``.
    """
    try:
        from spacr.qt.ai import providers
    except Exception:                                            # noqa: BLE001
        return
    empty = str(tmp_path_factory.getbasetemp() / "no-vscode-home")
    monkeypatch.setattr(providers, "_codex_home", lambda: empty)


@pytest.fixture(autouse=True)
def _no_test_runs_a_real_installer(monkeypatch):
    """Refuse to start a vendor installer from any test.

    Item 420 made Install the DEFAULT button of the prompt a provider that
    is not set up opens, and that button runs ``curl ... | bash`` or
    ``npm install -g`` on the machine running the tests. A test that
    answers the prompt by pressing its first accept button -- the way
    ``answer_the_dialog`` in test_the_setup_screen_signs_you_in.py does --
    would install a real CLI the moment its stand-in provider gained
    install rows. Every process an install starts goes through
    ``spacr.qt.ai.cli_install._spawn``, so that is refused here; a test
    that means to run a real process (a shell script in ``tmp_path``)
    sets ``_spawn`` itself, which replaces this.
    """
    try:
        from spacr.qt.ai import cli_install
    except Exception:                                            # noqa: BLE001
        yield
        return

    def refuse(command, *_args, **_kwargs):
        raise AssertionError(
            f"a test was about to run a real installer: {command!r}. "
            f"Replace spacr.qt.ai.cli_install._spawn in the test.")

    monkeypatch.setattr(cli_install, "_spawn", refuse)
    yield


#: Sandbox for everything the app keeps under `~/.spacr`. Session-wide and
#: created once, like the QSettings one above.
_DOT_SPACR_SANDBOX = Path(
    tempfile.mkdtemp(prefix="spacr-dot-spacr-")).resolve()
_atexit.register(_shutil.rmtree, str(_DOT_SPACR_SANDBOX), True)

#: `spacr.qt.sound_synth.CACHE_ENV`, spelled out so `pytest_configure` can
#: set it without importing spacr before collection.
_SOUND_CACHE_ENV = "SPACR_SOUND_CACHE"


@pytest.fixture(autouse=True)
def _isolated_dot_spacr_store(monkeypatch):
    """Keep the run journal and the plate queue out of the real `~/.spacr`.

    THIS IS NOT HYGIENE, IT IS A BUG THAT SHIPPED. Measured on the
    maintainer's machine 2026-09-03: `~/.spacr/runs` held 11,046 run
    folders and 7,323 of them were named `__job` or `___job` -- the app_key
    a test fixture opens a run with, written the same afternoon. So Home's
    Totals panel read "11,027 runs" to somebody who had done about a dozen,
    Recent runs listed four `_job` rows that navigate to a module that does
    not exist, and `~/.spacr/queue.json` held seven queued plates pointing
    at `/tmp/x`. Every one of those was a test's, and all three were
    reported as application bugs because from the outside that is exactly
    what they look like.

    Redirected at the FUNCTION that resolves the path rather than by moving
    `HOME`, because moving `HOME` for the session moves conda's, matplotlib's
    and Qt's caches too, and this suite is not the place to find out what
    that breaks. Both modules call their resolver on every use -- checked --
    so nothing captures the real path at import time.

    A test that wants its own directory still monkeypatches these itself and
    wins, because `monkeypatch` is LIFO: `test_home_v2._queue_at` already
    does exactly that and keeps working.
    """
    root = _DOT_SPACR_SANDBOX / "runs"
    root.mkdir(parents=True, exist_ok=True)
    try:
        from spacr import run_journal
    except Exception:                                            # noqa: BLE001
        pass
    else:
        # The real resolver is kept reachable under a name of its own.
        # Replacing the module attribute is what makes the sandbox work,
        # and it also makes the three lines of `runs_root` itself
        # unreachable from any test -- including the one whose whole
        # subject is that a first-ever launch CREATES the directory rather
        # than assuming it. A stash is more honest than that test undoing
        # the sandbox wholesale.
        monkeypatch.setattr(run_journal, "unsandboxed_runs_root",
                            run_journal.runs_root, raising=False)
        monkeypatch.setattr(run_journal, "runs_root", lambda: root,
                            raising=False)
        # Run-finished notification secrets: never the real OS keyring, and
        # never the real ~/.spacr file. The real two are stashed, as
        # `runs_root` is, so their own tests can reach them deliberately.
        monkeypatch.setattr(run_journal, "unsandboxed_notify_secrets_path",
                            run_journal._notify_secrets_path, raising=False)
        monkeypatch.setattr(run_journal, "unsandboxed_notify_keyring",
                            run_journal._notify_keyring, raising=False)
        monkeypatch.setattr(
            run_journal, "_notify_secrets_path",
            lambda: _DOT_SPACR_SANDBOX / "notification_secrets.json",
            raising=False)
        monkeypatch.setattr(run_journal, "_notify_keyring", lambda: None,
                            raising=False)
    try:
        from spacr.qt import plate_queue
    except Exception:                                            # noqa: BLE001
        pass
    else:
        monkeypatch.setattr(
            plate_queue, "_queue_path",
            lambda: _DOT_SPACR_SANDBOX / "queue.json", raising=False)
    # Item 700: the anonymised-report switch, notice flag, install id and
    # queue get a folder per test, and the transport refuses to connect.
    try:
        from spacr import crashreport
    except Exception:                                            # noqa: BLE001
        pass
    else:
        reports = _DOT_SPACR_SANDBOX / "anonymous_reports" / uuid.uuid4().hex
        monkeypatch.setattr(crashreport, "_reports_dir", lambda: reports,
                            raising=False)

        def _no_relay(request, timeout):
            raise OSError("tests never reach spaCR's relay")

        monkeypatch.setattr(crashreport, "_open_url", _no_relay,
                            raising=False)
    # The community catalogue a fetch keeps in the model cache: a file per
    # test, never the real cache, so one test's rows never reach another.
    try:
        from spacr import model_zoo
    except Exception:                                            # noqa: BLE001
        pass
    else:
        kept = (_DOT_SPACR_SANDBOX / "shared_catalogue"
                / f"{uuid.uuid4().hex}.json")
        monkeypatch.setattr(model_zoo, "_shared_catalogue_file",
                            lambda: kept, raising=False)
    yield


#: Where chaining pins go during a test. See `_isolated_chaining_pin_store`.
_PIN_SANDBOX = Path(tempfile.mkdtemp(prefix="spacr-chaining-pins-")).resolve()
_atexit.register(_shutil.rmtree, str(_PIN_SANDBOX), True)

#: `spacr.chaining.PIN_STATE_ENV`, spelled out so `pytest_configure` can set
#: it without importing spacr before collection.
_PIN_STATE_ENV = "SPACR_CHAINING_PINS"


@pytest.fixture(autouse=True)
def _isolated_chaining_pin_store(request, monkeypatch):
    """Give every test its own chaining pin file, never the real one.

    THE SAME BUG AS `~/.spacr`, IN A STORE NOBODY WAS LOOKING AT. A
    module's remembered `src` lives in XDG *state* storage
    (`~/.local/state/spacr/chaining/pins.json`), not under XDG_CONFIG_HOME,
    so neither the QSettings sandbox nor `tests/qt`'s XDG_CONFIG_HOME move
    reached it. Measured 2026-09-15 on the maintainer's machine: the real
    file pinned Mask's `src` to
    `/tmp/pytest-of-olafsson/pytest-2295/test_head_loaddata0/plate1` and
    Timelapse's to another pytest directory. The app then opened Mask on a
    deleted test folder, and a tutorial recording isolated with
    XDG_CONFIG_HOME showed that path in its Source field before any data
    had been loaded.

    Per test, not per session, because a pin is exactly the kind of state
    that makes one test's outcome depend on which test ran before it.
    `pin_store()` re-reads `state_path()` on every call, so a screen built
    inside the test picks this file up without any cache reset.
    """
    digest = _hashlib.sha1(
        request.node.nodeid.encode("utf-8", "replace")).hexdigest()[:16]
    monkeypatch.setenv(_PIN_STATE_ENV,
                       str(_PIN_SANDBOX / "per-test" / digest / "pins.json"))
    yield


@pytest.fixture(autouse=True)
def _isolated_lock_folder(request, monkeypatch):
    """Give every test its own instance and project lock folder.

    Project locks are claimed by path, and parallel workers share fixture
    folders: without this, a worker would find another worker's lock and
    open the "project open in another window" dialog with nobody to answer.
    """
    digest = _hashlib.sha1(
        request.node.nodeid.encode("utf-8", "replace")).hexdigest()[:16]
    monkeypatch.setenv("SPACR_LOCK_DIR",
                       str(_PIN_SANDBOX / "locks" / digest))
    yield


@pytest.fixture(autouse=True)
def _isolated_qsettings_store(request):
    """Give every test its own QSettings directory, and prove it stayed there.

    Autouse and declared in the ROOT conftest so it is set up before any
    per-module preference fixture and torn down after all of them — which is
    what makes the teardown assertion meaningful.
    """
    if not _QSETTINGS_ACTIVE:
        yield
        return
    digest = _hashlib.sha1(
        request.node.nodeid.encode("utf-8", "replace")).hexdigest()[:16]
    per_test = _QSETTINGS_SANDBOX / "per-test" / digest
    _redirect_qsettings(per_test)
    try:
        yield
    finally:
        escaped = ([p for p in _qsettings_probe_paths()
                    if not _inside_allowed_root(p)]
                   if _QSETTINGS_PATHS_REDIRECTABLE else [])
        damaged = [p for p, was in _QSETTINGS_REAL_STATE.items()
                   if _stat_signature(p) != was]
        # Always restore the sandbox, even on failure, so one leaky module
        # cannot drag the rest of the session down with it. Re-baselining the
        # real files keeps the blame on the FIRST test that touched them
        # instead of failing every test that runs after it.
        _redirect_qsettings(_QSETTINGS_SANDBOX)
        for path in damaged:
            _QSETTINGS_REAL_STATE[path] = _stat_signature(path)
        if escaped:
            raise AssertionError(
                "QSettings escaped the test sandbox.\n"
                f"  resolved outside the sandbox: {escaped}\n"
                f"  real files touched: {damaged}\n"
                "Use `QSettings(str(tmp_path / 'x.ini'), QSettings.IniFormat)` "
                "or monkeypatch the module's `_settings` factory. "
                "`QSettings.setPath(IniFormat, ...)` does NOT redirect "
                "`QSettings(org, app)` — that constructor is NativeFormat.")
        if damaged:
            # A changed real file with the sandbox still correctly in place
            # means something OUTSIDE this process wrote it — a second pytest
            # run, or the app itself. Warn rather than fail: an unrelated
            # process must not be able to turn this suite red.
            import warnings
            warnings.warn(
                "the real QSettings files changed while a test ran, but this "
                f"process was correctly sandboxed: {damaged}. Another process "
                "is writing them.", RuntimeWarning, stacklevel=1)


@pytest.fixture
def console_info_enabled(_isolated_qsettings_store):
    """Enable INFO explicitly for tests that inspect routine console output."""
    import logging
    from spacr.qt import preferences

    files = preferences.get_log_file_levels()
    console = preferences.get_log_console_levels()
    preferences.set_log_levels(files | {logging.INFO}, console | {logging.INFO})
    try:
        yield
    finally:
        preferences.set_log_levels(files, console)


# ---------------------------------------------------------------------------
# CI suite classification
# ---------------------------------------------------------------------------

_INTEGRATION_MODULE_TOKENS = (
    "e2e",
    "integration",
    "pipeline",
    "real_data",
    "real_dataset",
)


def _automatic_ci_markers(path):
    """Return path-derived suite markers used to partition CI.

    Resource and duration markers stay explicit on tests because they encode
    runtime requirements. Qt ownership and integration scope are structural:
    every module below ``tests/qt`` is a Qt test, while modules whose names
    advertise an end-to-end, pipeline, integration, or real-data boundary are
    integration tests. Keeping these two rules here prevents a newly added Qt
    or end-to-end module from silently leaking into the fast suite.
    """
    test_path = Path(str(path))
    markers = set()
    if "tests" in test_path.parts and "qt" in test_path.parts:
        markers.add("qt")
    if any(token in test_path.stem for token in _INTEGRATION_MODULE_TOKENS):
        markers.add("integration")
    return markers


def _ci_file_shard(path, count):
    """Return a stable zero-based CI shard for one test module path."""
    test_path = Path(str(path))
    try:
        label = test_path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        label = test_path.as_posix()
    digest = _hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(count)


#: How much of the card a `@pytest.mark.gpu` test needs before it is worth
#: starting, in MiB. Generous: the tiles and batches in this suite are tiny,
#: so this is a check that the card is USABLE rather than a measurement of
#: any particular test. Override with SPACR_PYTEST_GPU_ROOM_MB.
GPU_ROOM_MB = int(os.environ.get("SPACR_PYTEST_GPU_ROOM_MB", "1500"))


def _no_room_on_the_gpu():
    """Why a GPU test cannot run right now, or '' when it can.

    THE CARD IS SHARED. Another session's training run holding 21 GiB of 24
    is the ordinary state of this machine, and nothing here may do anything
    about it -- a test does not get to kill somebody's training. Nine tests
    across four files failed with `torch.OutOfMemoryError: Tried to allocate
    20.00 MiB` for exactly that reason, which is red for a condition that
    has nothing to do with spaCR.

    Checked ONCE PER TEST rather than at collection, because the card fills
    and empties while a long suite runs.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return "no CUDA device"
    try:
        import torch
    except Exception:                                        # noqa: BLE001
        return "torch is not installed"
    if not torch.cuda.is_available():
        return "no CUDA device"
    try:
        free, total = torch.cuda.mem_get_info()
    except Exception:                                        # noqa: BLE001
        # An older driver with no mem_get_info: let the test try, and let a
        # real OOM be a real failure. Guessing would be worse.
        return ""
    free_mb, total_mb = free / (1024 * 1024), total / (1024 * 1024)
    if free_mb >= GPU_ROOM_MB:
        return ""
    return (f"the GPU is busy: {free_mb:.0f} MiB free of {total_mb:.0f}, "
            f"and this needs about {GPU_ROOM_MB}")


class _LiveQtWidgetRef:
    """A pytest-qt widget reference that forgets a widget Qt already deleted.

    pytest-qt keeps a weak reference to each ``qtbot.addWidget`` widget and,
    at teardown, calls ``close()`` on whatever the reference still returns.
    A ``WA_DeleteOnClose`` dialog the test closed on purpose (Escape on the
    QC field browser, the user closing a text report) is destroyed by the
    ``DeferredDelete`` pytest-qt delivers just before that loop. Its Python
    wrapper lives on only while an uncollected reference cycle holds it, and
    with automatic collection off (``spacr.qt.gc_policy``) that depends on
    which tests the worker ran before. When it does live on, ``close()``
    raises "Internal C++ object already deleted" and the next test's setup
    reports "previous item was not torn down properly". A widget whose C++
    side is gone has nothing left to close, so it resolves to ``None`` here,
    which is exactly what pytest-qt does for a collected wrapper.
    """

    def __init__(self, ref):
        self._ref = ref

    def __call__(self):
        widget = self._ref()
        if widget is None:
            return None
        if _REAL_QT_IS_VALID is None:
            return widget
        return widget if _REAL_QT_IS_VALID(widget) else None


def _real_qt_is_valid():
    """``shiboken6.isValid`` as imported, before any test can replace it.

    pytest-qt resolves the widget references during teardown, while a
    test's ``monkeypatch`` is still in force. A test that replaces
    ``shiboken6.isValid`` to exercise a fallback
    (``tests/qt/test_live_zoom_endings.py`` makes it raise ImportError)
    would otherwise have that replacement answer for pytest-qt too, and
    the error it raises lands in teardown and fails the next test's setup
    with "previous item was not torn down properly".
    """
    try:
        from shiboken6 import isValid
    except ImportError:
        return None
    return isValid


_REAL_QT_IS_VALID = _real_qt_is_valid()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    """Let pytest-qt close only the registered widgets Qt has not deleted.

    ``tryfirst`` puts this outside pytest-qt's own ``trylast`` teardown
    wrapper, so the references are replaced before pytest-qt reads them. The
    check itself is lazy: it runs when pytest-qt resolves each reference,
    after it has delivered the pending deletions.
    """
    widgets = getattr(item, "qt_widgets", None)
    if widgets:
        item.qt_widgets = [
            (_LiveQtWidgetRef(ref), before_close)
            for ref, before_close in widgets]
    outcome = yield
    _no_test_leaves_the_working_directory_or_repo_root_files_changed(item)
    return outcome


def pytest_runtest_setup(item):
    """Skip a GPU-marked test when the shared card has no room for it.

    ONE PLACE RATHER THAN PER FILE. Every test that needs the card already
    carries `@pytest.mark.gpu`, and a guard written into each file is a
    guard the next file will not have.
    """
    _remember_the_working_directory(item)
    if item.get_closest_marker("posix_only") is not None and os.name == "nt":
        pytest.skip("exercises a POSIX-only code path or API")
    if item.get_closest_marker("needs_symlink") is not None and not _symlinks_available():
        pytest.skip("creating a symbolic link needs a privilege this account lacks")
    if item.get_closest_marker("gpu") is None:
        return
    trouble = _no_room_on_the_gpu()
    if trouble:
        pytest.skip(trouble)


_SYMLINKS = []


def _symlinks_available() -> bool:
    """Whether this process may create a symbolic link (Windows needs Developer Mode or a privilege)."""
    if not _SYMLINKS:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="spacr-symlink-probe-") as folder:
            try:
                os.symlink(folder, os.path.join(folder, "link"), target_is_directory=True)
                _SYMLINKS.append(True)
            except (OSError, NotImplementedError):
                _SYMLINKS.append(False)
    return _SYMLINKS[0]


# ---------------------------------------------------------------------------
# The run ends, even when shutting down does not
# ---------------------------------------------------------------------------
#
# A pytest run can finish every test and still never report. Once the session
# is over pytest's own ``--timeout`` is gone -- it is a per-test guard -- so a
# process that will not exit stops the run somewhere after the last test and
# before the summary line, with no test to blame and no output to read. Under
# ``-n`` it is worse: the controller waits on workers that have already
# written their results and are burning a core apiece, so the run costs hours
# and produces nothing.
#
# Python joins every NON-DAEMON thread before it finalises, which is what
# turns one forgotten thread into an unbounded wait, and Qt adds its own ways
# to stall on the way out. Neither can be fixed by guessing, so what is
# installed here is the thing that makes the next one findable: the threads
# that will hold the interpreter open are named while the run can still print,
# and a watchdog turns an endless shutdown into a stack dump for every thread
# followed by a non-zero exit.
#
# THE BUDGET STARTS THE INSTANT THE LAST TEST ENDS, from the innermost
# ``pytest_runtestloop`` wrapper, and that timing is the point.
# ``pytest_sessionfinish`` is one hook with many implementations and this
# file's runs last of them, so arming there leaves the whole of teardown up to
# that moment unguarded -- and teardown is where the expensive work is.
# pytest-cov writes the run's coverage data from the tail of its OWN
# ``pytest_runtestloop`` wrapper, before any ``sessionfinish`` runs at all, and
# a distributed worker reports itself finished from the tail of xdist's
# ``sessionfinish`` wrapper. A run that stalls anywhere in there has already
# written its data and has not yet printed a summary, which is precisely the
# shape this guard exists for, and a watchdog armed at the end of
# ``sessionfinish`` is on the far side of it.
#
# Armed from the end of the test loop instead, the budget covers every
# teardown after the last test: the rest of the loop's wrappers, every
# ``sessionfinish``, ``pytest_unconfigure``, ``atexit`` and interpreter
# finalisation. ``pytest_sessionfinish`` then RE-ARMS, so a shutdown that is
# honestly slow is measured from the point the reporting plugins have finished
# rather than from the last test.

_WORKER_TIMEOUT_STDERR = pytest.StashKey()


def _worker_timeout_stderr(config):
    """Retain uncaptured stderr before a worker's first thread timeout."""
    stream = config.stash.get(_WORKER_TIMEOUT_STDERR, None)
    if stream is not None:
        return stream
    from contextlib import nullcontext

    capture = config.pluginmanager.getplugin("capturemanager")
    disabled = capture.global_and_fixture_disabled() if capture else nullcontext()
    with disabled:
        try:
            try:
                descriptor = sys.stderr.fileno()
            except (AttributeError, ValueError):
                descriptor = sys.__stderr__.fileno()
            stream = os.fdopen(os.dup(descriptor), "w", buffering=1,
                               encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            return None
    config.stash[_WORKER_TIMEOUT_STDERR] = stream
    config.add_cleanup(stream.close)
    return stream


@pytest.hookimpl(optionalhook=True, tryfirst=True)
def pytest_timeout_set_timer(item, settings):
    """Send an xdist thread timeout's existing report to retained stderr.

    execnet discards worker stdout, where pytest-timeout's terminal writer
    normally prints. A forked child can keep the worker's transport open even
    after its timeout exits, hiding both the diagnostic and the worker death.
    Only the expiry callback changes its output stream; pytest-timeout keeps
    its debugger detection, capture flush, stack formatting and failure exit.
    """
    if settings.method != "thread" or not hasattr(item.config, "workerinput"):
        return None
    stream = _worker_timeout_stderr(item.config)
    if stream is None:
        return None
    from pytest_timeout import timeout_timer

    def expired():
        writer = item.config.get_terminal_writer()
        original = writer._file
        try:
            writer._file = stream
            timeout_timer(item, settings)
        finally:
            writer._file = original

    timer = _threading.Timer(settings.timeout, expired)
    timer.name = f"pytest_timeout {item.nodeid}"

    def cancel():
        timer.cancel()
        timer.join()

    item.cancel_timeout = cancel
    timer.start()
    return True


SHUTDOWN_WATCHDOG_ENV = "SPACR_PYTEST_SHUTDOWN_WATCHDOG_S"

#: Seconds the interpreter may take to shut down after the last test before
#: every thread's stack is dumped and the process is killed. Generous, so an
#: honestly slow teardown is never mistaken for a stall; ``0`` turns it off.
SHUTDOWN_WATCHDOG_S = float(os.environ.get(SHUTDOWN_WATCHDOG_ENV, "300"))

REPORT_WATCHDOG_ENV = "SPACR_PYTEST_REPORT_WATCHDOG_S"

#: Seconds the phase between the last test and the summary line may take.
#: Longer than the interpreter's own shutdown budget because that phase holds
#: the one operation here that is legitimately slow -- combining and reporting
#: a distributed run's coverage, which is minutes of real work on a project
#: this size. Killing that would break the runs this guard exists to protect,
#: so it is bounded rather than trusted. Turning the shutdown watchdog off
#: turns this off with it, since the default is derived from it.
REPORT_WATCHDOG_S = float(
    os.environ.get(REPORT_WATCHDOG_ENV, SHUTDOWN_WATCHDOG_S * 4))


def teardown_budget(config):
    """How long this process may take between its last test and its summary.

    A distributed WORKER gets the short budget, because none of the slow work
    the long one exists for happens in one: a collocated worker saves its
    coverage data and stops, and the combining and reporting are the
    controller's job. A worker that goes quiet for the shutdown budget is
    stuck, and it is the process most worth shooting quickly -- the whole run
    waits on it, and until it says something there is nothing to read.
    """
    return (SHUTDOWN_WATCHDOG_S if hasattr(config, "workerinput")
            else REPORT_WATCHDOG_S)


def threads_that_outlive_the_session():
    """Every non-daemon thread that will hold the interpreter open at exit.

    Daemon threads are deliberately not reported: they cannot delay
    finalisation, and this suite ends with a handful of them on every run, so
    listing them would bury the one thread that matters.
    """
    return [thread for thread in _threading.enumerate()
            if thread is not _threading.main_thread()
            and thread.is_alive() and not thread.daemon]


def _threads_that_outlive_the_session_report(threads):
    """What to print about threads that will delay the interpreter's exit."""
    listed = "\n".join(
        f"    {thread.name!r} -> {getattr(thread, '_target', None)!r}"
        for thread in threads)
    return (
        f"{len(threads)} non-daemon thread(s) are still running now the "
        f"session is over:\n{listed}\n"
        "Python joins each of them before it finalises, so the run cannot "
        "report until they end. Whatever started one owes it a stop.")


#: How many retained widgets are worth mentioning. A Qt run ALWAYS ends with a
#: live QApplication -- pytest-qt's is session-scoped -- so saying so every
#: time would train the reader to skip the one report that matters. A healthy
#: run of this suite ends in the tens, and its measured worst accumulation was
#: five figures, so the number below separates "normal" from "the tree is the
#: reason this process is still working".
RETAINED_WIDGETS_WORTH_SAYING = 5000

#: ``(widgets, top-level windows)`` as the last test that could ask saw them.
#: Filled by `_count_what_this_test_left_running`, read by
#: `qt_things_that_outlive_the_session`, which must not ask Qt itself.
_LAST_LIVE_WIDGET_COUNT = (-1, -1)
_LAST_LIVE_WIDGET_TYPES = None


def qt_things_that_outlive_the_session():
    """Everything Qt owns that can keep a finished run from exiting.

    ``threading.enumerate`` cannot see any of it, which is why a wedged run
    used to be reported as "no non-daemon threads" and nothing else. A
    ``QThread`` that has executed Python appears there as a DAEMON ``Dummy-N``
    and is filtered out with the harmless ones; a ``QApplication`` is not a
    thread at all. Both decide how a finished run ends anyway -- Qt waits on a
    running QThread while the application is torn down, and teardown costs
    what the retained tree is big -- so each is named with the number that
    makes it actionable rather than left to be guessed at.

    Read-only by construction. Nothing is stopped, closed or deleted: the one
    fixture in this suite's history that reached across live widgets during
    teardown crashed the run three different ways, and a diagnostic that can
    do that is worse than no diagnostic. Every probe is guarded, so a run
    without PySide6, or one whose Qt state is already half gone, reports what
    it can and stays quiet about the rest.
    """
    said = []

    # ASKED DURING THE LAST TEST, NOT HERE. `app.allWidgets()` at session
    # finish SEGFAULTS -- reproducible on its own, eight passing tests in
    # `tests/test_cov_w2_4_metadata_mapper.py` and then
    #
    #     Fatal Python error: Segmentation fault
    #     Current thread ...:
    #       File "tests/conftest.py", line 916 in
    #                                   qt_things_that_outlive_the_session
    #
    # and a chunk of forty files reports exit 139 with no summary, which the
    # sweep reads as a dead chunk rather than as a green one.
    #
    # THE `try/except` ABOVE THIS WAS NEVER GOING TO HELP: a segfault is not
    # an exception. This file's own warning -- "the one fixture in this
    # suite's history that reached across live widgets during teardown
    # crashed the run three different ways" -- turns out to cover reading
    # too, not only stopping and deleting. Read-only is not the same as
    # safe when the objects are already half gone.
    widgets, windows = _LAST_LIVE_WIDGET_COUNT
    if widgets < 0:
        # NOTHING REMEMBERED, SO ASK -- and this is the case where asking is
        # safe. The remembered count is filled between tests, so a run that
        # has none is one where no Qt test ran to fill it: the subprocess
        # probe in `tests/test_teardown_watchdog_arming.py`, which builds a
        # tree of its own and needs this report to name it. There is no long
        # suite's worth of half-torn-down Qt behind it.
        try:
            from PySide6.QtWidgets import QApplication
            live = QApplication.instance()
            if live is not None:
                widgets = len(live.allWidgets())
                windows = len(live.topLevelWidgets())
        except Exception:                                        # noqa: BLE001
            widgets = windows = -1
    if widgets >= 0:
        if widgets >= RETAINED_WIDGETS_WORTH_SAYING:
            said.append(
                f"    a QApplication is still alive holding {widgets} "
                f"widget(s) and {windows} top-level window(s); destroying "
                f"that tree one object at a time is the last thing the "
                f"process does")

    try:
        from spacr.qt import bridge
        handles = bridge.registry().active()
        parked = len(bridge._PARKED_THREADS)
    except Exception:                                            # noqa: BLE001
        handles, parked = [], 0
    for handle in handles:
        said.append(f"    a registered job is still running: "
                    f"{getattr(handle, 'app_key', 'job')!r}")
    if parked:
        said.append(f"    {parked} QThread(s) are parked -- they outlived the "
                    f"widget that owned them and were never seen to stop")

    try:
        from spacr.qt import job_runner
        runners = [runner for runner in list(job_runner._LIVE_RUNNERS)
                   if runner.is_busy()]
    except Exception:                                            # noqa: BLE001
        runners = []
    if runners:
        said.append(f"    {len(runners)} JobRunner(s) are still busy; each "
                    f"owns a QThread that shutdown() was never called on")

    try:
        import multiprocessing
        children = multiprocessing.active_children()
    except Exception:                                            # noqa: BLE001
        children = []
    for child in children:
        said.append(f"    a child process is still alive: {child.name!r} "
                    f"(pid {child.pid}); Python joins it at exit")

    return said


def _qt_things_report(said):
    """What to print about the Qt state that will delay the process's exit."""
    listed = "\n".join(said)
    return (
        f"{len(said)} thing(s) other than a Python thread can hold this "
        f"process open now the session is over:\n{listed}\n"
        "None of it is joined by Python, so none of it is named by the thread "
        "report above; each is still a reason a finished run burns a core "
        "instead of printing a summary.")


def arm_shutdown_watchdog(seconds):
    """Dump every thread's stack and kill the process if shutdown stalls.

    Returns whether the watchdog was armed. ``sys.__stderr__`` rather than
    ``sys.stderr`` because faulthandler writes through a file DESCRIPTOR and
    the replacement a distributed run installs has none.
    """
    if seconds <= 0:
        return False
    stream = sys.__stderr__ or sys.stderr
    try:
        _faulthandler.dump_traceback_later(seconds, exit=True, file=stream)
    except (AttributeError, ValueError, OSError):
        return False
    return True


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtestloop(session):
    """Start the shutdown budget the moment the last test is over.

    Innermost of the loop's wrappers on purpose, so the code after the
    ``yield`` runs before any other plugin's teardown does -- including the
    coverage write, which is the last thing a wedged run is known to have
    finished. Nothing is reported here: at this point the reporting plugins
    have not run and the threads that matter may still be retiring normally.
    Reporting is ``pytest_sessionfinish``'s job, and it re-arms the watchdog
    when it is done.
    """
    yield
    arm_shutdown_watchdog(teardown_budget(session.config))


#: ``test nodeid -> (runners it left busy, threads it left parked)``, for
#: every test that ended with more of either than it started with.
#:
#: WHY PER TEST AND NOT ONLY AT THE END. The session report below names how
#: many QThreads are still alive when everything is over, which is the right
#: number to know and the wrong one to act on: it cannot say WHICH test left
#: them, and a full ``tests/qt`` run does not reach that report anyway.
#:
#: Measured 2026-09-10: the whole directory in one process wedged after
#: roughly 2,400 tests, blocked in ``futex_do_wait`` with 108 live threads
#: and no CPU time accruing, and the same five files re-run alone finished
#: in 57 seconds. A leak that only deadlocks in aggregate is exactly the
#: kind a per-test count finds and a session total cannot.
#:
#: READ-ONLY, LIKE THE SESSION REPORT, and for the reason its docstring
#: gives: "the one fixture in this suite's history that reached across live
#: widgets during teardown crashed the run three different ways". This
#: counts two list lengths. It stops nothing and touches nothing.
THREAD_LEAKS_BY_TEST: dict = {}


def _live_thread_counts():
    """``(busy JobRunners, parked QThreads)``, or ``(0, 0)`` off Qt.

    ALREADY-IMPORTED MODULES ONLY, for the reason
    :func:`_drain_live_runners` gives: this runs after every test in the
    repository, and most of them have never heard of Qt.
    """
    runners = parked = 0
    module = sys.modules.get("spacr.qt.job_runner")
    if module is not None:
        try:
            runners = sum(1 for runner in list(module._LIVE_RUNNERS)
                          if runner.is_busy())
        except Exception:                                        # noqa: BLE001
            runners = 0
    module = sys.modules.get("spacr.qt.bridge")
    if module is not None:
        try:
            parked = len(module._PARKED_THREADS)
        except Exception:                                        # noqa: BLE001
            parked = 0
    return runners, parked


#: How long a runner may take to stop before it is parked instead.
#:
#: A QUARTER SECOND, not the three that `shutdown_all` defaults to. A job
#: that has not finished by then is parked by `bridge.drain_thread` rather
#: than terminated, which is the same outcome three seconds later -- and the
#: budget is paid per LEAKING test, of which there are dozens. Measured over
#: four files and 184 tests: seven runners drained in 0.00 s total, because
#: a job whose widget has gone is almost always already finished and merely
#: never collected.
DRAIN_TIMEOUT_MS = 250


@pytest.fixture(autouse=True)
def _count_what_this_test_left_running(request):
    """Record any QThread this test leaves behind, then stop it.

    THE RECORDING AND THE STOPPING ARE ONE FIXTURE ON PURPOSE. The count has
    to be taken before the drain or it is always zero, and the drain has to
    happen or the next test inherits the thread.

    WHY THE DRAIN IS NOT A TEST SMELL BEING PAPERED OVER. `JobRunner` stops
    itself from its widget's `closeEvent`, and `shutdown_all` runs on
    application quit. A test hits NEITHER: it builds a widget, the test
    ends, the widget is destroyed without a close and without a quit, and
    the QThread lives on. Measured -- the leaked runners are named
    `'measure usage'`, `'column picker'` and so on, one per test, each
    owned by a widget whose C++ half is already gone. Sixty-nine tests in
    one quarter of `tests/qt`, and not one of them is doing anything wrong.

    So this is the harness supplying the lifecycle event the application
    supplies for itself, using the application's OWN function for it.

    READ-ONLY IT IS NOT, and that deserves the warning that
    `qt_things_that_outlive_the_session` carries: the one fixture in this
    suite's history that reached across live widgets during teardown
    crashed the run three different ways. This one calls a single supported
    entry point, `job_runner.shutdown_all`, which exists to be called while
    widgets are still alive and parks anything it cannot stop. It was
    measured over 184 tests before it was written: 7 drained, 0.00 s, 0
    still busy at the end, nothing crashed.
    """
    before = _live_thread_counts()
    yield
    after = _live_thread_counts()
    grew = (after[0] - before[0], after[1] - before[1])
    if grew[0] > 0 or grew[1] > 0:
        THREAD_LEAKS_BY_TEST[request.node.nodeid] = grew
    if after[0] > 0:
        _drain_live_runners()
    _remember_the_live_widget_count()


def _remember_the_live_widget_count(*, include_types: bool = False) -> None:
    """Ask Qt how big the retained tree is WHILE IT IS STILL SAFE TO ASK.

    `qt_things_that_outlive_the_session` used to call `app.allWidgets()`
    itself, from `pytest_sessionfinish`, and segfaulted -- see the note
    there. Here the application is between tests and fully alive, which is
    the same question asked at a moment that answers it.

    IMPORTED ONLY IF IT IS ALREADY IMPORTED, for the reason
    `_drain_live_runners` gives: a test that has never touched Qt has no
    widgets, and pulling PySide6 in to discover that would put it into
    thousands of processes that do not want it.

    Opt-in snapshots propagate native query errors rather than reporting a false empty tree.

    :param include_types: cache primitive class counts only for the opt-in safe setup snapshot.
    """
    global _LAST_LIVE_WIDGET_COUNT, _LAST_LIVE_WIDGET_TYPES

    if include_types:
        _LAST_LIVE_WIDGET_TYPES = None
    module = sys.modules.get("PySide6.QtWidgets")
    if module is None:
        return
    try:
        app = module.QApplication.instance()
        if app is None:
            return
        widgets = app.allWidgets()
        windows = app.topLevelWidgets()
        _LAST_LIVE_WIDGET_COUNT = (len(widgets), len(windows))
    except Exception:                                            # noqa: BLE001
        _LAST_LIVE_WIDGET_COUNT = (-1, -1)
        if include_types:
            raise
        return
    if include_types:
        from collections import Counter

        _LAST_LIVE_WIDGET_TYPES = {
            'widgets': dict(Counter(type(widget).__module__ + '.' + type(widget).__qualname__
                                    for widget in widgets)),
            'top_levels': dict(Counter(type(widget).__module__ + '.' + type(widget).__qualname__
                                       for widget in windows)),
        }


def _drain_live_runners():
    """Stop every busy JobRunner, or park what will not stop.

    IMPORTED ONLY IF IT IS ALREADY IMPORTED. A test that has never touched
    Qt has no runners to drain, and pulling `spacr.qt.job_runner` in to
    discover that would put PySide6 into thousands of processes that do not
    want it.
    """
    module = sys.modules.get("spacr.qt.job_runner")
    if module is None:
        return
    try:
        module.shutdown_all(DRAIN_TIMEOUT_MS)
    except Exception:                                            # noqa: BLE001
        # An optimisation, not a guarantee. A drain that fails leaves the
        # thread exactly where it was, which is where it would have been
        # without this fixture at all.
        pass


def _thread_leak_report():
    """The tests that left a QThread running, worst first."""
    if not THREAD_LEAKS_BY_TEST:
        return ""
    ranked = sorted(THREAD_LEAKS_BY_TEST.items(),
                    key=lambda row: sum(row[1]), reverse=True)
    runners = sum(value[0] for value in THREAD_LEAKS_BY_TEST.values())
    parked = sum(value[1] for value in THREAD_LEAKS_BY_TEST.values())
    lines = [f"{len(ranked)} test(s) ended with a QThread still running: "
             f"{runners} busy JobRunner(s) and {parked} parked thread(s) "
             f"between them. Each one is a thread the rest of the session "
             f"carries."]
    for nodeid, (left_runners, left_parked) in ranked[:20]:
        parts = []
        if left_runners:
            parts.append(f"{left_runners} runner(s)")
        if left_parked:
            parts.append(f"{left_parked} parked")
        lines.append(f"    {nodeid}  --  {', '.join(parts)}")
    if len(ranked) > 20:
        lines.append(f"    ... and {len(ranked) - 20} more")
    return "\n".join(lines)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Name what would hold the run open, then bound how long it may.

    Last of its kind on purpose: the threads worth reporting are the ones
    still alive after every other plugin has had its teardown, and the
    watchdog re-armed here must cover whatever happens after this.
    """
    config = session.config
    # A distributed worker has a terminal reporter that prints nowhere the
    # user will see, and a wedged WORKER is the case this exists for, so its
    # own stderr -- which the controller relays -- is the only channel that
    # reaches anybody.
    distributed = hasattr(config, "workerinput")
    reporter = (None if distributed
                else config.pluginmanager.get_plugin("terminalreporter"))

    def _say(message):
        if reporter is not None:
            reporter.write_line(message, yellow=True)
        else:
            print(message, file=sys.stderr, flush=True)

    lingering = threads_that_outlive_the_session()
    if lingering:
        _say(_threads_that_outlive_the_session_report(lingering))
    held = qt_things_that_outlive_the_session()
    if held:
        _say(_qt_things_report(held))
    leaked = _thread_leak_report()
    if leaked:
        _say(leaked)
    if not arm_shutdown_watchdog(SHUTDOWN_WATCHDOG_S) \
            and SHUTDOWN_WATCHDOG_S > 0:
        # Said out loud rather than swallowed: a watchdog nobody armed is
        # exactly as useful as no watchdog, and the run it was meant to bound
        # would otherwise stop with no explanation at all.
        _say(f"the shutdown watchdog could not be armed; set "
             f"{SHUTDOWN_WATCHDOG_ENV}=0 to stop trying")


# ---------------------------------------------------------------------------
# One collection node per directory
# ---------------------------------------------------------------------------
#
# A conftest's fixtures are scoped to the DIRECTORY the conftest sits in.
# Every supported pytest 8.x release records that scope as
# ``FixtureDef.baseid`` and matches it against ancestor nodeids. pytest 8.0
# passes a nodeid string into ``getfixturedefs``; pytest 8.4 passes the Node,
# but the visibility rule on either side of that private-API change is the
# same stable nodeid ancestry.
#
# ``Session.collect`` re-collects a directory WITHOUT de-duplicating it when a
# bare FILE path is named on the command line ("for backward compat, files
# given directly multiple times on the command line should not be
# deduplicated"). Re-collecting a directory builds fresh child nodes, so a
# second Directory node appears for a directory that was already collected --
# and the conftest is not parsed a second time, because that parse is deferred
# to the FIRST Directory collection and consumed there.
#
# Duplicate Directory objects therefore do not by themselves hide fixtures on
# supported pytest. They are still canonicalised because collection hooks and
# plugins may keep node-local state, and one path answering with two nodes is
# an unstable tree whose behaviour can otherwise depend on argument order.
#
#     pytest tests/qt/test_a.py tests/test_b.py tests/qt/test_c.py
#
# collects tests/qt, then re-collects tests for the bare middle file, then
# reaches test_c through the SECOND tests/qt node. The invariant below folds
# those duplicate directory nodes together while deliberately leaving file
# duplication alone.
#
# Making a directory answer with ONE node for the whole session removes the
# hazard at its source: the conftest parse and the tests underneath it then
# refer to the same object no matter how many times collection walks the
# directory. Files are deliberately left alone, so naming a file twice still
# runs it twice.

_DIRECTORY_NODES_ATTR = "_spacr_directory_nodes"


def canonical_directory_children(registry, children):
    """Return ``children`` with every directory replaced by its first node.

    ``registry`` maps a directory path to the node this session already uses
    for it and is filled in as new directories are met. Non-directory children
    are passed through untouched, so a file named twice on the command line
    still collects twice.
    """
    canonical = []
    replaced = False
    for child in children:
        if isinstance(child, pytest.Directory):
            first = registry.setdefault(child.path, child)
            if first is not child:
                child = first
                replaced = True
        canonical.append(child)
    return canonical if replaced else children


class _OneNodePerDirectory:
    """Keep a directory's collection node stable for the whole session."""

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector):
        report = yield
        if isinstance(collector, pytest.Directory) and report.result:
            session = collector.session
            registry = getattr(session, _DIRECTORY_NODES_ATTR, None)
            if registry is None:
                registry = {}
                setattr(session, _DIRECTORY_NODES_ATTR, registry)
            registry.setdefault(collector.path, collector)
            report.result = canonical_directory_children(
                registry, report.result)
        return report


def _directory_fixture_nodeid(fixturedef):
    """Return the directory nodeid for a fixture defined by a conftest.

    Supported pytest 8.x records the stable, path-like ``baseid``. Accept a
    node-bearing representation defensively as well, but do not mistake a
    fixture defined in a test module for a directory fixture: only functions
    whose source really is a ``conftest.py`` qualify through ``baseid``.
    """
    node = getattr(fixturedef, "node", None)
    if isinstance(node, pytest.Directory):
        return node.nodeid

    baseid = getattr(fixturedef, "baseid", None)
    function = getattr(fixturedef, "func", None)
    code = getattr(function, "__code__", None)
    source = getattr(code, "co_filename", "")
    if baseid and Path(source).name == "conftest.py":
        return baseid
    return None


def _registered_fixture_definitions(fixture_manager):
    """Yield fixture names and definitions from the running pytest registry."""
    all_definitions = getattr(fixture_manager, "_get_all_fixture_defs", None)
    if callable(all_definitions):
        for definition in all_definitions():
            yield definition.argname, definition
        return
    registry = getattr(fixture_manager, "_arg2fixturedefs", None) or {}
    for name, definitions in registry.items():
        for definition in definitions:
            yield name, definition


def directory_fixture_expectations(fixture_manager):
    """Map a directory's nodeid to the fixture names its conftest defines.

    Read back off the fixtures pytest actually registered rather than by
    importing conftests, so a fixture added tomorrow is covered without this
    being edited.

    A pytest that no longer keeps its registry where this reads it answers
    with nothing, so an upgrade cannot stop the suite collecting. It stops
    being SILENT one line down: the test that pins what this finds in a live
    session fails, which is the right place for "the check needs updating" to
    show up.
    """
    expectations = {}
    for argname, fixturedef in _registered_fixture_definitions(fixture_manager):
        nodeid = _directory_fixture_nodeid(fixturedef)
        if nodeid is not None:
            expectations.setdefault(nodeid, set()).add(argname)
    return expectations


def lost_directory_conftest_fixtures(fixture_manager, items, expectations):
    """Return the conftest fixtures their own tests can no longer request.

    One entry per ``(directory nodeid, fixture name, witness test)``. Empty is
    the healthy answer: a fixture defined in ``tests/qt/conftest.py`` must be
    resolvable from every test collected under ``tests/qt``.

    Checked once per distinct chain of collection nodes rather than once per
    test, because every test sharing a chain shares its fixture visibility.
    """
    if not expectations:
        return []
    lost = []
    checked = set()
    for item in items:
        chain = item.listchain()
        signature = tuple(id(node) for node in chain[:-1])
        if signature in checked:
            continue
        checked.add(signature)
        # pytest 8.4 changed this private API's second argument from a nodeid
        # string to the requesting Node. Support the whole declared pytest
        # 8.x range without catching lookup failures that should remain
        # visible to the suite.
        requester = (item if pytest.version_tuple[:2] >= (8, 4)
                     else item.nodeid)
        for node in chain:
            for argname in sorted(expectations.get(node.nodeid, ())):
                if not fixture_manager.getfixturedefs(argname, requester):
                    lost.append((node.nodeid, argname, item.nodeid))
    return lost


def directory_conftest_parse_nodes(fixture_manager, items=None):
    """Map each conftest directory nodeid to its collection-tree node.

    A fixture definition may expose its collection node directly; supported
    pytest 8.x instead exposes the stable ``FixtureDef.baseid``. In that case,
    recover a representative node with the same nodeid from collected item
    chains. This preserves the duplicate-node diagnosis without claiming that
    fixture visibility itself depends on node identity.

    A pytest that keeps its registry somewhere else answers with nothing, for
    the same reason ``directory_fixture_expectations`` does.
    """
    parse_nodes = {}
    nodeids = set()
    for _argname, fixturedef in _registered_fixture_definitions(fixture_manager):
        node = getattr(fixturedef, "node", None)
        if isinstance(node, pytest.Directory):
            parse_nodes.setdefault(node.nodeid, node)
        nodeid = _directory_fixture_nodeid(fixturedef)
        if nodeid is not None:
            nodeids.add(nodeid)
    if items is None:
        session = getattr(fixture_manager, "session", None)
        items = getattr(session, "items", ())
    for item in items or ():
        for node in item.listchain():
            if isinstance(node, pytest.Directory) and node.nodeid in nodeids:
                parse_nodes.setdefault(node.nodeid, node)
    return parse_nodes


def directories_collected_twice(items, parse_nodes=None):
    """Return the directory nodeids this run holds more than one node for.

    Two distinct node objects carrying one nodeid in the collected tree is
    the direct evidence. ``parse_nodes`` adds the other half: a directory
    node distinct from the representative conftest-directory node was
    collected twice even when the tests hanging off the first node are all
    gone -- a ``-k`` selection or a shard can remove that half of the evidence.

    ``None`` means there was nothing to look at: no collection node in the
    whole list was a directory, so no duplicate was ruled either in or out.
    An empty set is the opposite answer -- directories were examined and none
    of them was collected twice.
    """
    seen = {}
    twice = set()
    for item in items:
        for node in item.listchain():
            if not isinstance(node, pytest.Directory):
                continue
            first = seen.setdefault(node.nodeid, node)
            if first is not node:
                twice.add(node.nodeid)
            parsed = (parse_nodes or {}).get(node.nodeid)
            if parsed is not None and parsed is not node:
                twice.add(node.nodeid)
    if not seen:
        return None
    return twice


#: Whether the running pytest hides a directory conftest's fixtures when
#: that directory is collected twice.
#:
#: THE TWO MODELS DIFFER AND THE MESSAGE HAS TO SAY WHICH ONE IT IS IN.
#: pytest 8.x and 9.0.x match ``FixtureDef.baseid`` against ancestor nodeids
#: (``FixtureManager._matchfactories``), so the duplicate node is a violated
#: invariant that does NOT by itself hide anything. pytest 9.1 resolves
#: against the collected node (``fixturedef.node in parent_nodes``), so the
#: duplicate IS the disappearance. Telling a reader the wrong one sends them
#: looking for a second fault that is not there -- or past the only one that
#: is. The boundary is 9.1, read off the 9.0.0, 9.0.3 and 9.1.0 sources
#: (cired8: the floor job's pytest 9.0.0 was taken for the node model).
DUPLICATE_NODE_HIDES_FIXTURES = pytest.version_tuple[:2] >= (9, 1)

_ORDERING_MODEL = (
    "On this pytest ({version}) a duplicated directory node IS the cause: "
    "fixtures are resolved against the collected node, so the copy that "
    "carries them is not the copy the tests hang under. Repairing the "
    "duplicate restores them."
    if DUPLICATE_NODE_HIDES_FIXTURES else
    "On this pytest ({version}) fixtures match by stable baseid, so the "
    "duplicate node alone does not explain their disappearance; it is "
    "nevertheless a second violated invariant that must be repaired or "
    "ruled out before diagnosing plugin state."
).format(version=pytest.__version__)

_ORDERING_CAUSE = (
    "This run has a COLLECTION ORDERING fault alongside the missing "
    "fixture: a directory whose conftest defines fixtures was collected "
    f"twice. {_ORDERING_MODEL} The duplicate is triggered "
    "by interleaving files from different directories, e.g. "
    "'pytest tests/qt/test_a.py tests/test_b.py tests/qt/test_c.py'.\n"
    "\n"
    "tests/conftest.py keeps one collection node per directory to "
    "prevent this; if you are reading this message, that guard no longer "
    "covers the case at hand. Run the directories as separate "
    "invocations until it does -- the alternative is a run whose summary "
    "line reads as a pass.")

_EVICTED_CAUSE = (
    "The conftest was EVICTED, not accompanied by a duplicate directory. "
    "Each directory listed above was collected exactly ONCE in this run, so "
    "the collection-tree invariant has been ruled out. The conftest was "
    "imported and its fixtures were registered, and then they stopped being "
    "reachable: something may have cleared it from sys.modules, reloaded it, "
    "or unregistered the plugin. Look at what the files in this run do to "
    "module state, and run them one file at a time to find which.")


def _conftest_fixtures_went_missing(lost, collected_twice=None):
    """The message a lost conftest gets, instead of a missing-fixture error.

    ``collected_twice`` is the set of directory nodeids the run holds more
    than one collection node for, and it picks which CAUSE is named. A
    duplicated directory adds the ordering diagnosis; a directory collected
    once does not. ``None`` means nobody looked, and the message keeps the
    conservative ordering wording used for that evidence-free case.
    """
    listed = "\n".join(
        f"    {argname!r} comes from the conftest in {directory}, and "
        f"{witness} cannot request it"
        for directory, argname, witness in lost[:10])
    more = f"\n    ... and {len(lost) - 10} more" if len(lost) > 10 else ""
    header = (f"{len(lost)} conftest fixture(s) are not visible to the tests "
              f"they belong to:\n{listed}{more}\n")

    directories = sorted({directory for directory, _, _ in lost})
    if collected_twice is None:
        out_ordered, evicted = directories, []
    else:
        out_ordered = [d for d in directories if d in collected_twice]
        evicted = [d for d in directories if d not in collected_twice]

    causes = []
    if out_ordered and collected_twice is None:
        causes.append(_ORDERING_CAUSE)
    elif out_ordered:
        causes.append(f"Collected twice: {', '.join(out_ordered)}.\n"
                      f"{_ORDERING_CAUSE}")
    if evicted:
        causes.append(f"Collected once: {', '.join(evicted)}.\n"
                      f"{_EVICTED_CAUSE}")
    return "\n\n".join([header, *causes])


def _check_directory_conftest_fixtures(session, items):
    """Fail the run loudly when a conftest's fixtures went missing.

    The collected tree is asked whether the directory really was collected
    twice, so the message names the cause it can show rather than the cause
    this was first found by.

    That question is only asked once something is already lost, so a healthy
    run pays for the lookup of the fixtures and nothing else.
    """
    fixture_manager = getattr(session, "_fixturemanager", None)
    if fixture_manager is None:
        return
    expectations = directory_fixture_expectations(fixture_manager)
    lost = lost_directory_conftest_fixtures(fixture_manager, items,
                                            expectations)
    if not lost:
        return
    collected_twice = directories_collected_twice(
        items, directory_conftest_parse_nodes(fixture_manager, items))
    raise pytest.UsageError(
        _conftest_fixtures_went_missing(lost, collected_twice))


# TRANSLATIONS AND TUTORIALS ARE ON HOLD (maintainer, 2026-11-24). The one
# switch is the file tools/TRANSLATIONS_ON_HOLD: while it exists, the tests
# below are skipped with its first line as the reason, and the i18n tools
# treat stale reviewed translations as debt (English is used). Delete that
# file to resume; nothing else needs changing. An entry is a test file or a
# node-id prefix; only translation and tutorial checks belong here, never a
# functional test.
_ON_HOLD_SWITCH = Path(__file__).resolve().parents[1] / "tools" / "TRANSLATIONS_ON_HOLD"
_ON_HOLD_TESTS = (
    "tests/test_api_i18n_extractor.py",
    "tests/test_documentation_i18n.py",
    "tests/test_every_ops_panel_label_is_reviewed.py",
    "tests/test_runtime_i18n_syntax.py",
    "tests/test_the_reviewed_runtime_reporter_tells_moved_from_stale.py",
    "tests/qt/test_external_i18n_catalogs.py",
    "tests/qt/test_i18n_caption_arrivals.py",
    "tests/qt/test_i18n_caption_ratchet.py",
    "tests/qt/test_module_tooltip_i18n.py::test_reviewed_summary_hashes_match_current_builtin_sources",
    "tests/qt/test_a_folded_module_stays_in_the_localization_inventory.py::"
    "test_no_reviewed_translation_is_bound_to_a_key_that_left_the_inventory",
    # the generated tutorial copy tools/tutorials/*/79_module_inputs_outputs.json still says
    # "Batch Runner"; rebuilding it is tutorial work, which is on hold
    "tests/test_module_workflow_map.py",
    # reviewed translation records stranded by settings changes (ops_prefix_fdr_scale
    # removed by 1129, rewritten tooltips); re-pointing them is translation work
    "tests/test_the_two_settings_tables_agree.py::"
    "test_a_settings_change_has_not_stranded_reviewed_translations",
    # the caption refresh fixtures lack the immutable baseline catalog record
    # (KeyError immutable_baseline_cat...); caption refresh is translation work
    "tests/test_caption_refresh_refuses_unreviewed_writes.py",
    # asserts the strict stale-reviewed-API-hash rejection, which the hold switch turns
    # into translation debt in tools/build_documentation_i18n.py (_ALLOW_STALE_REVIEWS)
    "tests/test_api_catalog_assembly_processes.py::"
    "test_spawned_worker_keeps_strict_review_rejection_at_the_explicit_path",
    # dated API-translation contracts that pin the exact current docstrings and
    # signatures of decode_rule, resolve_settings, prefix_settings, compare_summary
    # and fdr_report (also read by the held API i18n tests); later items N7
    # (92c6549a30), 1051 (42516b4397), 1052 (f1c2a9686a) and 1129 (815d8e4b5b,
    # 5ac77f730b) revised those docs, and recording the revisions is API review work
    "tests/test_ops_neighbour_sources_1013.py::"
    "test_predecessor_bridge_rejects_current_source_and_signature_drift",
    "tests/test_ops_neighbour_sources_1013.py::"
    "test_new_callable_validator_retains_unrelated_entries_and_checks_parameters",
    "tests/test_ops_neighbour_sources_1013.py::"
    "test_neighbour_adapter_changes_only_bound_revisions_after_existing_adapter",
    "tests/test_ops_fdr_never_1014.py::"
    "test_never_api_contracts_bind_the_actual_source_and_historical_revisions",
    # the same kind of approved API docstring records (1013 decode_rule, 534
    # run_spatial_masks) no longer match sources revised by 1025/1052/1129;
    # re-approving them is API review work
    "tests/test_docstring_correctness.py::"
    "test_callable_boundary_is_cross_checked_with_i18n_extractor",
    "tests/test_docstring_correctness.py::"
    "test_public_callable_inventory_is_source_derived_not_docstring_derived",
    # the README's Python-support paragraph changed to "3.10 through 3.14" with the
    # 3.10 floor (44b6f6db4c); its eight reviewed translations still describe the old
    # range, and re-reviewing them is translation work
    "tests/test_the_light_install_numbers_are_honest.py::"
    "test_every_current_readme_prose_heading_and_list_has_all_nine_source_bound_targets",
    # the checkout size in the English README was measured again (467 -> 554 MB,
    # 2026-12-13); its nine reviewed translations still state the old one
    "tests/test_the_light_install_numbers_are_honest.py::"
    "test_both_source_install_sections_read_as_reviewed_prose_in_every_language",
    # these four compare the nine translated catalogs with English help that was
    # rewritten since (62e1f8098a, ce63f3d3a6, c8442db1d7); the functional
    # parts of the same files still run, and translating the new text is on hold
    "tests/qt/test_f564_compiled_checkpoint_controls.py::"
    "test_actual_checkpoint_labels_and_help_use_compiled_targets",
    "tests/qt/test_suggest_runtime_n610.py::"
    "test_actual_suggest_controls_and_console_use_reviewed_language",
    "tests/qt/test_make_masks_settings_explain_themselves.py::"
    "test_every_help_string_on_the_panel_has_an_exact_catalog_row",
    "tests/qt/test_power_screen.py::"
    "test_rendered_power_form_retranslates_semantic_tooltips",
)


def _skip_tests_on_hold(items):
    """Skip the translation and tutorial checks while the hold switch exists."""
    if not _ON_HOLD_SWITCH.is_file():
        return
    reason = _ON_HOLD_SWITCH.read_text(encoding="utf-8").splitlines()[0].strip()
    marker = pytest.mark.skip(reason=reason)
    for item in items:
        if item.nodeid.startswith(_ON_HOLD_TESTS):
            item.add_marker(marker)


def pytest_collection_modifyitems(session, config, items):
    """Guard conftest visibility, then apply CI markers and the file shard.

    The visibility check runs against the WHOLE collected list, before the
    shard below throws most of it away, so a lost conftest is reported from
    any shard rather than only from the one that happened to keep a witness.
    """
    _check_directory_conftest_fixtures(session, items)

    for item in items:
        for marker in _automatic_ci_markers(item.path):
            item.add_marker(getattr(pytest.mark, marker))
    _skip_tests_on_hold(items)

    count = int(os.environ.get("SPACR_PYTEST_FILE_SHARD_COUNT", "1"))
    index = int(os.environ.get("SPACR_PYTEST_FILE_SHARD_INDEX", "0"))
    if count < 1 or index < 0 or index >= count:
        raise pytest.UsageError(
            "SPACR_PYTEST_FILE_SHARD_INDEX must be within "
            f"[0, {count}); got {index}"
        )
    if count == 1:
        return

    selected = [item for item in items
                if _ci_file_shard(item.path, count) == index]
    deselected = [item for item in items
                  if _ci_file_shard(item.path, count) != index]
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


# Try to import matplotlib once with the Agg backend fixed. If unavailable,
# individual tests that need it will skip themselves.
try:  # pragma: no cover - import side effect only
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass


# ---------------------------------------------------------------------------
# Basic infra fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    """Deterministic numpy Generator."""
    return np.random.default_rng(0)


@pytest.fixture
def tmp_project_dir(tmp_path):
    """A fresh temp directory laid out like a spacr project."""
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    (tmp_path / "measurements").mkdir()
    return tmp_path


# ---------------------------------------------------------------------------
# Synthetic image fixtures
# ---------------------------------------------------------------------------

def _place_blobs(shape, n_blobs, rng, radius_range=(6, 14), max_intensity=60000):
    """Draw n_blobs bright circular blobs on a dark background."""
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    img = np.zeros(shape, dtype=np.uint16)
    for _ in range(n_blobs):
        cy = int(rng.integers(20, h - 20))
        cx = int(rng.integers(20, w - 20))
        r = int(rng.integers(*radius_range))
        intensity = int(rng.integers(int(max_intensity * 0.4), max_intensity))
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        img[mask] = np.maximum(img[mask], intensity)
    # Add a bit of gaussian background noise so np.min != np.max in flat regions.
    img = img + rng.integers(50, 200, size=shape, dtype=np.uint16)
    return img.astype(np.uint16)


@pytest.fixture
def synth_image_2d(rng):
    """256x256 uint16 grayscale image with ~8 bright blobs on dark background."""
    return _place_blobs((256, 256), n_blobs=8, rng=rng)


@pytest.fixture
def synth_image_3d(rng):
    """3-D image (Z=5, H=128, W=128) uint16."""
    return np.stack([_place_blobs((128, 128), n_blobs=6, rng=rng) for _ in range(5)])


@pytest.fixture
def synth_image_stack(rng):
    """4-D (T=3, C=2, H=128, W=128) uint16 timelapse-ish stack."""
    return np.stack(
        [
            np.stack([_place_blobs((128, 128), n_blobs=5, rng=rng) for _ in range(2)])
            for _ in range(3)
        ]
    )


# ---------------------------------------------------------------------------
# Synthetic label-mask fixtures
# ---------------------------------------------------------------------------

def _labeled_blobs(shape, n_blobs, rng, radius_range=(8, 16)):
    """Return an int32 label image where each blob has a unique id starting at 1."""
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    lbl = np.zeros(shape, dtype=np.int32)
    next_id = 1
    for _ in range(n_blobs):
        cy = int(rng.integers(20, h - 20))
        cx = int(rng.integers(20, w - 20))
        r = int(rng.integers(*radius_range))
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        # Skip if it would overlap an existing label (keep them disjoint).
        if lbl[mask].max() != 0:
            continue
        lbl[mask] = next_id
        next_id += 1
    return lbl


@pytest.fixture
def synth_mask_2d(rng):
    """256x256 int32 label mask, 6 disjoint blobs (ids 1..N)."""
    return _labeled_blobs((256, 256), n_blobs=6, rng=rng)


@pytest.fixture
def synth_masks_multi(rng):
    """Dict of aligned cell/nucleus/pathogen label masks for one 256x256 field."""
    cell = _labeled_blobs((256, 256), n_blobs=5, rng=rng, radius_range=(20, 30))
    # Nucleus sits inside cells; smaller radius, centered on cell centroids.
    nucleus = np.zeros_like(cell)
    from scipy.ndimage import center_of_mass
    for cell_id in np.unique(cell):
        if cell_id == 0:
            continue
        cy, cx = center_of_mass(cell == cell_id)
        yy, xx = np.mgrid[: cell.shape[0], : cell.shape[1]]
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= 6 ** 2
        nucleus[m] = cell_id
    # Pathogens: 0-2 small blobs scattered inside random cells.
    pathogen = np.zeros_like(cell)
    next_id = 1
    for _ in range(int(rng.integers(0, 3))):
        cell_ids = [i for i in np.unique(cell) if i != 0]
        if not cell_ids:
            break
        cid = int(rng.choice(cell_ids))
        cy, cx = center_of_mass(cell == cid)
        yy, xx = np.mgrid[: cell.shape[0], : cell.shape[1]]
        offset_y = int(rng.integers(-10, 11))
        offset_x = int(rng.integers(-10, 11))
        m = (yy - (cy + offset_y)) ** 2 + (xx - (cx + offset_x)) ** 2 <= 3 ** 2
        m = m & (cell == cid)  # keep pathogen inside its cell
        if m.any():
            pathogen[m] = next_id
            next_id += 1
    return {"cell": cell, "nucleus": nucleus, "pathogen": pathogen}


# ---------------------------------------------------------------------------
# Synthetic DataFrames & sqlite
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_measurements(rng):
    """A DataFrame with typical spacr measurement columns for 40 objects."""
    n = 40
    plates = ["plate1"] * n
    rows = rng.integers(1, 9, size=n)  # A..H analog
    cols = rng.integers(1, 13, size=n)
    wells = [f"{chr(ord('A')+r-1)}{c:02d}" for r, c in zip(rows, cols)]
    fields = rng.integers(1, 4, size=n)
    prcs = [f"{p}_{w}_{f}" for p, w, f in zip(plates, wells, fields)]
    return pd.DataFrame(
        {
            "plate": plates,
            "row": rows,
            "column": cols,
            "well": wells,
            "field": fields,
            "prc": prcs,
            "object_label": np.arange(1, n + 1),
            "cell_area": rng.uniform(200, 4000, size=n),
            "cell_channel_0_mean_intensity": rng.uniform(500, 40000, size=n),
            "cell_channel_1_mean_intensity": rng.uniform(500, 40000, size=n),
            "nucleus_area": rng.uniform(80, 900, size=n),
            "pathogen_count": rng.integers(0, 5, size=n),
        }
    )


@pytest.fixture
def synth_sqlite_db(tmp_path, synth_measurements):
    """A file-backed sqlite database with a minimal spacr-ish schema."""
    db_path = tmp_path / "measurements.db"
    con = sqlite3.connect(db_path)
    try:
        synth_measurements.to_sql("cell", con, index=False)
        # A dummy annotation table many spacr helpers assume exists.
        anno = pd.DataFrame(
            {
                "prc": synth_measurements["prc"].unique(),
                "annotation": 0,
            }
        )
        anno.to_sql("png_list", con, index=False)
    finally:
        con.close()
    return db_path


# ---------------------------------------------------------------------------
# Cellpose mock contract
# ---------------------------------------------------------------------------
#
# Every ``CellposeModel`` stand-in in this suite used to be spelled
# ``def eval(self, x=None, **kwargs)``. A ``**kwargs`` mock accepts ANY
# argument, so it cannot tell a legal call from an illegal one — which is how
# spaCR's hard-coded ``channel_axis=3`` survived fifteen green tests while
# raising ``IndexError: tuple index out of range`` on every real run.
#
# The cure is not to re-assert a literal value (that just moves the guess into
# the test and drifts as spaCR's shapes change). It is to hand the exact
# ``(x, channel_axis, z_axis, do_3D)`` combination to the same validator the
# real ``CellposeModel.eval`` runs first — ``cellpose.transforms.convert_image``
# — which is pure numpy, CPU-only and offline. If spaCR ever passes an axis
# Cellpose rejects, the mock now fails with the production error.


class _MissingChannelAxis:
    """Sentinel: ``eval()`` was called with no ``channel_axis`` at all."""

    __slots__ = ()

    def __repr__(self):  # pragma: no cover - debugging aid only
        return "<no channel_axis passed>"


#: Default for a mock's ``channel_axis`` parameter. Distinct from ``None``,
#: which is a *legal* value meaning "auto-detect the channel axis".
MISSING_CHANNEL_AXIS = _MissingChannelAxis()


def check_cellpose_eval_call(x, channel_axis=MISSING_CHANNEL_AXIS, *,
                             z_axis=None, do_3D=False, stitch_threshold=0.0,
                             require_channel_axis=True):
    """Reject an ``eval()`` call the real ``CellposeModel.eval`` would reject.

    Mirrors Cellpose 4's own dispatch: a list (or 5-D array) is evaluated one
    element at a time with the same axis kwargs, and every leaf goes through
    ``transforms.convert_image(x, channel_axis=..., z_axis=..., do_3D=...)``.

    :param x: whatever spaCR passed as the image argument.
    :param channel_axis: the value spaCR passed, or
        :data:`MISSING_CHANNEL_AXIS` when it passed none.
    :param require_channel_axis: assert the caller named ``channel_axis``
        explicitly. True for the call sites that do (``spacr.object``,
        ``spacr.pipeline_v2``, ``spacr.spacr_cellpose``) so the value stays
        under contract; False where spaCR deliberately leaves Cellpose to
        auto-detect (``spacr.submodules``).
    :returns: list of converted images, in call order — the mock can size its
        canned masks from these rather than re-deriving the shape.
    :raises AssertionError: when ``channel_axis`` was required and omitted.
    :raises ValueError, IndexError: whatever Cellpose itself would raise.
    """
    if require_channel_axis:
        assert channel_axis is not MISSING_CHANNEL_AXIS, (
            "model.eval() was called without channel_axis. spaCR must pass it "
            "explicitly at this call site so its value stays covered by this "
            "contract; a mock that defaults it silently accepts the "
            "channel_axis=3 that broke every real run."
        )
    axis = None if channel_axis is MISSING_CHANNEL_AXIS else channel_axis

    from cellpose import transforms

    # Cellpose recurses over a list before it converts anything, so a batch is
    # only legal if every element is.
    if isinstance(x, (list, tuple)):
        images = list(x)
    else:
        arr = np.asarray(x)
        images = list(arr) if arr.squeeze().ndim == 5 else [arr]

    converted = []
    for image in images:
        converted.append(transforms.convert_image(
            np.asarray(image), channel_axis=axis, z_axis=z_axis,
            do_3D=(do_3D or stitch_threshold > 0)))
    return converted


# ---------------------------------------------------------------------------
# Yokogawa microscopy fixtures — CellVoyager (default) and CQ1 filename styles
# ---------------------------------------------------------------------------
#
# CellVoyager filename regex (see spacr/utils.py::_get_regex):
#     {plateID}_{wellID}_T{timeID}F{fieldID}L{laserID}A{AID}Z{sliceID}C{chanID}.tif
#
# CQ1 filename regex:
#     W{wellID}F{fieldID}T{timeID}Z{sliceID}C{chanID}.tif
#     wellID is an integer 1..384 that spacr converts to A01..P24.

def _write_tif(path, arr):
    """Save an image as a real TIFF (tifffile if available, else Pillow)."""
    try:
        import tifffile
        tifffile.imwrite(str(path), arr)
        return
    except Exception:
        pass
    from PIL import Image
    Image.fromarray(arr).save(str(path))


def _make_field(rng, shape=(128, 128)):
    """Small deterministic uint16 field image with a few blobs."""
    return _place_blobs(shape, n_blobs=int(rng.integers(2, 6)), rng=rng)


@pytest.fixture
def yokogawa_cellvoyager_dir(tmp_path, rng):
    """
    A temp directory of TIFFs following the Yokogawa CellVoyager naming.

    Layout (deterministic):
      * 1 plate  ('plate1')
      * 2 wells  ('A01', 'A02')
      * 2 fields (F001, F002)
      * 2 channels (C01, C02)
      * 1 z-slice, 1 timepoint, 1 laser, 1 action
    -> 8 TIFFs total.

    Yields the directory path plus a manifest so tests can assert what was
    written.
    """
    src = tmp_path / "cellvoyager"
    src.mkdir()
    manifest = []
    for well in ("A01", "A02"):
        for field in ("001", "002"):
            for chan in ("01", "02"):
                fname = f"plate1_{well}_T0001F{field}L01A01Z01C{chan}.tif"
                img = _make_field(rng)
                _write_tif(src / fname, img)
                manifest.append(
                    {"plate": "plate1", "well": well, "field": field,
                     "channel": chan, "path": str(src / fname)}
                )
    return {"src": src, "manifest": manifest,
            "metadata_type": "cellvoyager",
            "n_wells": 2, "n_fields": 2, "n_channels": 2}


@pytest.fixture
def yokogawa_cq1_dir(tmp_path, rng):
    """
    A temp directory of TIFFs following the Yokogawa CQ1 naming.

    Uses integer well IDs (1..384) that spacr converts to A01..P24 via
    utils._convert_cq1_well_id. Here we use W1 (=A01) and W25 (=B01).
    """
    src = tmp_path / "cq1"
    src.mkdir()
    manifest = []
    for well_id, expected_well in ((1, "A01"), (25, "B01")):
        for field in ("001", "002"):
            for chan in ("1", "2"):
                fname = f"W{well_id}F{field}T0001Z01C{chan}.tif"
                img = _make_field(rng)
                _write_tif(src / fname, img)
                manifest.append(
                    {"well_id": well_id, "well": expected_well, "field": field,
                     "channel": chan, "path": str(src / fname)}
                )
    return {"src": src, "manifest": manifest,
            "metadata_type": "cq1",
            "n_wells": 2, "n_fields": 2, "n_channels": 2}


# ---------------------------------------------------------------------------
# Illumina sequencing fixtures — 3-barcode reads matching spacr's default
# regex.
# ---------------------------------------------------------------------------
#
# spacr's default barcode regex is:
#   ^(?P<column>.{8})TGCTG.*TAAAC(?P<grna>.{20,21})AACTT.*AGAAG(?P<row>.{8}).*
#
# so each read starts with an 8bp column barcode, then a constant TGCTG
# spacer, then some fill, then TAAAC + a 20-21bp gRNA, then AACTT..AGAAG,
# then an 8bp row barcode, then anything.
#
# The barcode reference is emitted as FASTA (one entry per barcode) AND
# CSV (with 'sequence' / 'name' columns), since spacr.sequencing itself
# consumes the CSV form via map_sequences_to_names().

def _rand_bases(rng, n):
    return "".join(rng.choice(list("ACGT"), size=n))


def _fastq_record(read_id, seq, qual_char="I"):
    qual = qual_char * len(seq)
    return f"@{read_id}\n{seq}\n+\n{qual}\n"


@pytest.fixture
def synth_barcodes(tmp_path, rng):
    """
    Build 3 barcode reference tables (columns, rows, gRNAs), each in BOTH
    FASTA and CSV form, and hand back the file paths + the raw sequences
    for use by test-read generators.

    Sizes: 4 columns, 4 rows, 6 gRNAs (small so the test suite stays fast).
    """
    N_COLUMNS = 4
    N_ROWS = 4
    N_GRNAS = 6

    # Deterministic barcode sequences.
    columns = {f"col{i+1}": _rand_bases(rng, 8) for i in range(N_COLUMNS)}
    rows = {f"row{i+1}": _rand_bases(rng, 8) for i in range(N_ROWS)}
    grnas = {f"grna{i+1}": _rand_bases(rng, 20) for i in range(N_GRNAS)}

    out_dir = tmp_path / "barcodes"
    out_dir.mkdir()

    def _write_fasta(path, name_to_seq):
        with open(path, "w") as f:
            for name, seq in name_to_seq.items():
                f.write(f">{name}\n{seq}\n")

    def _write_csv(path, name_to_seq):
        # spacr.sequencing.map_sequences_to_names expects 'sequence','name' columns.
        with open(path, "w") as f:
            f.write("sequence,name\n")
            for name, seq in name_to_seq.items():
                f.write(f"{seq},{name}\n")

    paths = {}
    for label, table in (("column", columns), ("row", rows), ("grna", grnas)):
        fasta = out_dir / f"{label}_barcodes.fasta"
        csv = out_dir / f"{label}_barcodes.csv"
        _write_fasta(fasta, table)
        _write_csv(csv, table)
        paths[f"{label}_fasta"] = str(fasta)
        paths[f"{label}_csv"] = str(csv)

    return {"columns": columns, "rows": rows, "grnas": grnas,
            "paths": paths, "dir": out_dir}


@pytest.fixture
def synth_illumina_reads(tmp_path, rng, synth_barcodes):
    """
    Build a paired-end Illumina FASTQ.gz pair whose R1 reads carry one
    column + one gRNA + one row barcode each, in the layout the default
    spacr regex expects. R2 mirrors R1 in this fixture.

    Yields:
      dict with 'r1_path', 'r2_path' (both .fastq.gz), 'n_reads',
      and 'truth' — a list of dicts telling the test which barcodes were
      injected into each read so tests can validate detection.
    """
    import gzip

    N_READS = 40
    truth = []
    col_seqs = list(synth_barcodes["columns"].items())
    row_seqs = list(synth_barcodes["rows"].items())
    grna_seqs = list(synth_barcodes["grnas"].items())

    lines_r1 = []
    lines_r2 = []
    for i in range(N_READS):
        col_name, col_seq = col_seqs[int(rng.integers(0, len(col_seqs)))]
        row_name, row_seq = row_seqs[int(rng.integers(0, len(row_seqs)))]
        grna_name, grna_seq = grna_seqs[int(rng.integers(0, len(grna_seqs)))]

        # Build a read exactly matching:
        #   {col:8}TGCTG{fill}TAAAC{grna:20-21}AACTT{fill}AGAAG{row:8}{trailing}
        # spacr's regex uses .* for the two fill regions.
        # THE ANCHOR'S OWN MIDDLE, not six random bases.
        #
        # `target_sequence` defaults to 'TGCTGTTTCCAGCATAGCTCTTAAAC', and
        # spaCR scans every read for an EXACT match of it -- reads without
        # one are skipped entirely. A random fill here put six arbitrary
        # bases where that constant belongs, so no read carried the anchor,
        # the module's own end-to-end test mapped 0 of 40 reads, and it
        # passed: it asserted only that the call returned.
        #
        # 'TGCTG' + this + 'TAAAC' is exactly the default anchor.
        fill1 = "TTTCCAGCATAGCTCT"
        fill2 = _rand_bases(rng, 6)
        trailing = _rand_bases(rng, 8)

        seq = (
            col_seq +
            "TGCTG" + fill1 +
            "TAAAC" + grna_seq +
            "AACTT" + fill2 +
            "AGAAG" + row_seq + trailing
        )

        # For paired-end Illumina, R2 comes off the opposite strand — the
        # simplest realistic fixture: R2 is the reverse complement of R1.
        # spacr.sequencing.paired_find_sequence_in_chunk_reads applies
        # reverse_complement(R2) before searching, so after that step R2
        # should equal R1 again and the target anchor is findable in both.
        def _rc(s):
            comp = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}
            return "".join(comp[b] for b in reversed(s))

        read_id = f"SIM:1:FCXX:1:1101:{i}:1"
        lines_r1.append(_fastq_record(read_id, seq))
        lines_r2.append(_fastq_record(read_id, _rc(seq)))
        truth.append({
            "read_id": read_id, "seq": seq,
            "column": col_name, "row": row_name, "grna": grna_name,
        })

    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    r1 = seq_dir / "sample_R1.fastq.gz"
    r2 = seq_dir / "sample_R2.fastq.gz"
    with gzip.open(r1, "wt") as fh:
        fh.write("".join(lines_r1))
    with gzip.open(r2, "wt") as fh:
        fh.write("".join(lines_r2))

    return {
        "r1_path": str(r1),
        "r2_path": str(r2),
        "n_reads": N_READS,
        "truth": truth,
        "src": str(seq_dir),
    }


# ---------------------------------------------------------------------------
# Hugging Face-backed fixtures: real Yokogawa CellVoyager images + spacr's
# canonical settings CSVs.
# ---------------------------------------------------------------------------
#
# These pull a small deterministic slice of two public HF datasets:
#   einarolafsson/toxo_mito       real 4-channel CellVoyager microscopy
#   einarolafsson/spacr_settings  the reference settings CSVs
#
# Tests that use them are marked @pytest.mark.network and probe the endpoint
# automatically. They skip in offline environments and run whenever the
# Hugging Face service is reachable. Fixtures are session-scoped since the
# payload is stable.
#
# Only 4 TIFFs (one plate/well/field, four channels) are pulled — enough
# to exercise the metadata extractor, the settings loader, and one mask
# generation pass, without downloading the full 210-file dataset.
#
# NONE of these fixtures may turn a spaCR failure into a skip. Only the two
# things this machine genuinely might not have — the network and the optional
# packages — are allowed to skip, and each is caught by its own exception type
# so a bug cannot borrow the excuse. ``hf_hub_download`` signals every fetch
# problem it has (HTTP status, DNS, timeout, missing entry, unwritable cache)
# as an ``OSError`` subclass: ``HfHubHTTPError`` -> ``requests.HTTPError`` ->
# ``RequestException`` -> ``OSError``. A ``TypeError`` from calling it wrong,
# or an ``AssertionError`` from spaCR, is not an OSError and now fails loudly.


@pytest.fixture(scope="session")
def hf_toxo_mito_field(tmp_path_factory):
    """Download one field (4 channels) from einarolafsson/toxo_mito.

    Returns a dict with:
      * src: path to the local directory containing the TIFFs
      * files: list of absolute file paths (4 TIFFs, one per channel)
      * plate/well/field: the metadata slice picked
    """
    from tests.resource_capabilities import endpoint_available
    if not endpoint_available():
        pytest.skip("network / huggingface.co unreachable")
    hf_hub_download = pytest.importorskip("huggingface_hub").hf_hub_download

    dst = tmp_path_factory.mktemp("hf_toxo_mito")
    target_files = [
        "plate1/plate1_E01_T0001F001L01A01Z01C02.tif",
        "plate1/plate1_E01_T0001F001L01A02Z01C01.tif",
        "plate1/plate1_E01_T0001F001L01A02Z01C04.tif",
        "plate1/plate1_E01_T0001F001L01A03Z01C03.tif",
    ]
    local_paths = []
    for rel in target_files:
        try:
            p = hf_hub_download(
                repo_id="einarolafsson/toxo_mito",
                filename=rel,
                repo_type="dataset",
                local_dir=str(dst),
            )
        except OSError as e:  # pragma: no cover - network path
            pytest.skip(f"HF download failed for {rel}: {e}")
        local_paths.append(p)
    return {
        "src": str(dst / "plate1"),
        "files": local_paths,
        "plate": "plate1",
        "well": "E01",
        "field": "001",
    }


def _ops_e2e_unpacked(ea, folder: Path, archive: str) -> None:
    """Download one pinned OPS end-to-end archive into ``folder`` and unpack it.

    :param ea: the :mod:`spacr.example_archives` module.
    :param folder: where it unpacks.
    :param archive: the archive's name in the repository.
    """
    requests = pytest.importorskip("requests")
    try:
        tar = ea.download_archive(ea.OPS_E2E_EXAMPLE_REPO, archive, folder,
                                  chunk_size=1 << 20)
    except (requests.exceptions.ConnectionError,
            requests.exceptions.Timeout) as exc:
        pytest.skip(f"huggingface.co unreachable: {exc}")
    except requests.exceptions.HTTPError as exc:
        status = getattr(exc.response, "status_code", 0) or 0
        if status >= 500:
            pytest.skip(f"huggingface.co server error {status}")
        raise
    ea.extract_example_archive(tar, folder)
    Path(tar).unlink(missing_ok=True)


def _ops_e2e_tier(tier: str) -> Path:
    """The unpacked OPS end-to-end test data of one tier, fetched once.

    The core tier is the ``ops_e2e`` example set; the full tier is the opt-in
    :data:`spacr.example_archives.OPS_E2E_FULL_ARCHIVE`. Each tier's
    phenotype and merge references (revision 2,
    :data:`spacr.example_archives.OPS_E2E_REFERENCE_ARCHIVES`; revision 3 for
    the core tier) are unpacked
    over it. Everything comes from the pinned revision and is refused when
    its SHA-256 differs. A tier already unpacked in the example cache is used
    without any request, so the tests run offline once it is there. Only an
    unreachable network or a server error skips; a checksum mismatch, a
    missing file or a spaCR error fails. Workers of one ``-n`` run take a
    file lock, so each archive is fetched once.

    :param tier: ``'core'`` or ``'full'``.
    :returns: the tier root, ``.../ops_testdata_funk2022_A1``.
    """
    from spacr import example_archives as ea

    core = ea.example_set_folder("ops_e2e")
    if tier == "core":
        folder = core
        archive = ea.EXAMPLE_ARCHIVES[ea.OPS_E2E_EXAMPLE_REPO]
    else:
        folder = core.parent / ea.OPS_E2E_FULL_FOLDER
        archive = ea.OPS_E2E_FULL_ARCHIVE
    present = ea.example_set("ops_e2e").is_present
    root = folder / "ops_testdata_funk2022_A1"
    # The core tier's phenotype and merge references are revision 3 (the
    # maintainer's nucleus-cell merge rule, 2026-11-23); the full tier's are
    # still revision 2's. A cache holding revision 2 gets revision 3 unpacked
    # over it, because its marker is missing.
    marker = {"core": "PROVENANCE_rev3_addendum.json",
              "full": "PROVENANCE_rev2_addendum.json"}[tier]
    references = root / "reference" / marker
    if present(folder) and references.is_file():
        return root
    from tests.resource_capabilities import endpoint_available
    if not endpoint_available():
        pytest.skip("network / huggingface.co unreachable and the OPS "
                    f"end-to-end {tier} tier is not cached")
    folder.parent.mkdir(parents=True, exist_ok=True)
    lock = open(folder.parent / f".{folder.name}.lock", "w")
    try:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:
            pass
        folder.mkdir(parents=True, exist_ok=True)
        if not present(folder):
            _ops_e2e_unpacked(ea, folder, archive)
        if not references.is_file():
            _ops_e2e_unpacked(ea, folder, ea.OPS_E2E_REFERENCE_ARCHIVES[tier])
    finally:
        lock.close()
    assert present(folder), f"{archive} unpacked without its markers"
    assert references.is_file(), f"the references unpacked without {marker}"
    return root


@pytest.fixture(scope="session")
def ops_e2e_core():
    """The OPS end-to-end test data, core tier (about 194 MB, cached)."""
    return _ops_e2e_tier("core")


@pytest.fixture(scope="session")
def ops_e2e_full():
    """The OPS end-to-end test data, full tier (1.25 GB, cached).

    Opt-in: skips unless ``SPACR_OPS_E2E_FULL=1``, and never runs in CI.
    """
    if os.environ.get("SPACR_OPS_E2E_FULL") != "1":
        pytest.skip("set SPACR_OPS_E2E_FULL=1 to fetch and test the full tier")
    return _ops_e2e_tier("full")


@pytest.fixture(scope="session")
def spacr_pipeline_run(tmp_path_factory, hf_toxo_mito_multi_fields):
    """
    Run the full `preprocess_generate_masks` pipeline ONCE per test session
    on a copy of the HF toxo_mito data, then hand the working directory
    (with all generated folders + masks + measurements) to every
    downstream test that wants to inspect it.

    Marked as skip if GPU / cellpose / HF is unavailable — see the tests
    that use this fixture; they carry the @pytest.mark.slow +
    @pytest.mark.gpu + @pytest.mark.network markers so the whole thing
    only runs when explicitly opted in.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA available for full pipeline test")
    pytest.importorskip("cellpose")

    import shutil
    work = tmp_path_factory.mktemp("spacr_pipeline")
    # Copy the HF TIFFs into a flat working dir (the pipeline expects a
    # flat directory of raw images).
    for src_path in hf_toxo_mito_multi_fields["files"]:
        shutil.copy(src_path, work / os.path.basename(src_path))

    from spacr.core import preprocess_generate_masks
    from spacr.settings import set_default_settings_preprocess_generate_masks

    settings = set_default_settings_preprocess_generate_masks(None)
    settings.update({
        "src": str(work),
        "metadata_type": "cellvoyager",
        "batch_size": 100,
        # channels are 0-indexed into the merged stack.
        "channels": [0, 1, 2, 3],
        # toxo_mito: C01=nucleus, C02=cell, C03=pathogen (0-indexed).
        "nucleus_channel": 0, "cell_channel": 1, "pathogen_channel": 2,
        "organelle_channel": None,
        "plot": False, "verbose": False, "test_mode": False, "timelapse": False,
        "n_jobs": 1, "adjust_cells": False, "delete_intermediate": False,
        # The e2e tests inspect the intermediate stack/ and masks/ folders.
        # Those are deleted once merged/ is built unless keep_intermediate is
        # set (default False since 1.4.6), so opt in here.
        "keep_intermediate": True, "keep_original_images": True,
        # These tests assert the v1 folders (stack/, masks/, <src>/fov.ome.zarr).
        "output_layout": "v1",
    })

    # No try/skip. Detecting that the mask pipeline stopped working on real
    # microscopy data is the entire purpose of this fixture; catching its
    # failure and reporting a skip made "the pipeline is broken" and "this box
    # has no GPU" look identical, and only the second one is an excuse. The
    # GPU / cellpose / network preconditions are already checked above.
    preprocess_generate_masks(settings)

    return {"src": str(work), "settings": settings,
            "n_input_fields": len(hf_toxo_mito_multi_fields["fields"])}


@pytest.fixture(scope="session")
def spacr_measure_run(spacr_pipeline_run):
    """Run measure_crop on the shared pipeline output ONCE per test session
    and hand back the measurements DB path + the src directory.

    Session-scoped so multiple test modules (pipeline_e2e,
    pipeline_training_analysis, ...) can inspect the same DB / PNG
    outputs without re-running the (~2 minute) mask + measure work per
    module.
    """
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings

    settings = get_measure_crop_settings(None)
    settings.update({
        "src": spacr_pipeline_run["src"],
        # After preprocess_generate_masks the merged stack is
        # [C0=nucleus_intensity, C1=cell_intensity, C2=pathogen_intensity,
        #  C3=organelle_intensity(unused), C4=cell_mask, C5=nucleus_mask,
        #  C6=pathogen_mask].
        "channels": [0, 1, 2, 3],
        "cell_chann_dim": 1, "nucleus_chann_dim": 0, "pathogen_chann_dim": 2,
        "cell_mask_dim": 4, "nucleus_mask_dim": 5, "pathogen_mask_dim": 6,
        "cytoplasm": True,
        "n_jobs": 1, "batch_size": 8, "verbose": False,
        # save_png=True so downstream tests can chain into generate_dataset
        # and apply_model on the resulting per-object crops. Measure writes
        # OME-Zarr crops by default since settings schema 949; these tests
        # cover the PNG route, so the format is selected explicitly.
        "plot": False, "save_png": True, "save_arrays": False,
        "crop_image_format": "png",
    })
    # No try/skip: same reasoning as spacr_pipeline_run. measure_crop failing
    # on the output spaCR itself just produced IS the regression this fixture
    # exists to surface.
    measure_crop(settings)
    return {
        "src": spacr_pipeline_run["src"],
        "db_path": os.path.join(
            spacr_pipeline_run["src"], "measurements", "measurements.db"
        ),
    }


@pytest.fixture(scope="session")
def hf_toxo_mito_multi_fields(tmp_path_factory):
    """Download several fields (each 4 channels) from einarolafsson/toxo_mito
    into a NEW temp directory — the full mask pipeline needs enough FOVs
    to form a valid batch and populate the channel folders.

    Returns:
      dict with src pointing at the plate directory that contains the flat
      list of Yokogawa CellVoyager TIFFs (as the pipeline expects) plus the
      manifest of what was downloaded.
    """
    from tests.resource_capabilities import (
        cuda_available,
        endpoint_available,
        package_available,
    )
    if not cuda_available():
        pytest.skip("no CUDA available for full pipeline test")
    if not package_available("cellpose"):
        pytest.skip("cellpose unavailable")
    if not endpoint_available():
        pytest.skip("network / huggingface.co unreachable")
    hf_hub_download = pytest.importorskip("huggingface_hub").hf_hub_download

    dst = tmp_path_factory.mktemp("hf_toxo_mito_multi")
    # 3 fields × 4 channels = 12 TIFFs — enough to satisfy batch checks
    # while staying under ~10 MB of download.
    fields = ("001", "009", "010")
    channel_layout = (
        ("A01Z01C02",),
        ("A02Z01C01",),
        ("A02Z01C04",),
        ("A03Z01C03",),
    )
    local_paths = []
    for f in fields:
        for (chan,) in channel_layout:
            rel = f"plate1/plate1_E01_T0001F{f}L01{chan}.tif"
            try:
                p = hf_hub_download(
                    repo_id="einarolafsson/toxo_mito",
                    filename=rel,
                    repo_type="dataset",
                    local_dir=str(dst),
                )
            except OSError as e:  # pragma: no cover
                pytest.skip(f"HF download failed for {rel}: {e}")
            local_paths.append(p)
    return {
        "src": str(dst / "plate1"),
        "files": local_paths,
        "plate": "plate1",
        "well": "E01",
        "fields": fields,
    }


@pytest.fixture(scope="session")
def hf_spacr_settings(tmp_path_factory):
    """Download the two reference settings CSVs from einarolafsson/spacr_settings."""
    from tests.resource_capabilities import endpoint_available
    if not endpoint_available():
        pytest.skip("network / huggingface.co unreachable")
    hf_hub_download = pytest.importorskip("huggingface_hub").hf_hub_download

    dst = tmp_path_factory.mktemp("hf_spacr_settings")
    paths = {}
    for name in ("gen_masks_settings.csv", "crop_measure_settings.csv"):
        try:
            p = hf_hub_download(
                repo_id="einarolafsson/spacr_settings",
                filename=name,
                repo_type="dataset",
                local_dir=str(dst),
            )
        except OSError as e:  # pragma: no cover
            pytest.skip(f"HF download failed for {name}: {e}")
        paths[name] = p
    return paths


def _forget_the_cached_accelerator():
    """Clear ``spacr.accelerator``'s cached device, if that module is loaded.

    Looks in ``sys.modules`` rather than importing: a module nobody has
    imported has cached nothing, and importing it here would drag torch
    into every test process that never asked for it.
    """
    accelerator = sys.modules.get("spacr.accelerator")
    reset = getattr(accelerator, "_reset_device_cache", None)
    if reset is not None:
        reset()


@pytest.fixture(autouse=True)
def _the_accelerator_verdict_does_not_leak_between_tests():
    """Start and end every test with no accelerator cached.

    ``resolve()`` caches the machine's accelerator the first time it is
    asked, which is right in production -- the answer cannot change
    mid-run. In a test process a cached answer leaks in BOTH directions:

    * OUT of a test. One that makes ``torch.cuda`` raise to prove the CPU
      fallback leaves "no GPU" cached, and monkeypatch undoes the torch
      patch but knows nothing about the cache. That is how
      tests/qt/test_a_preview_without_torch_still_segments.py failed.
    * INTO a test. On a machine WITH a GPU, a ``cuda:0`` cached before a
      test patches ``torch.cuda.is_available`` to False keeps answering
      ``cuda:0``: ``torch.load(map_location=cuda:0)`` then raises "Attempting
      to deserialize object on a CUDA device", or a device check reads
      ``'cuda:0' == 'cpu'``. CI has no GPU, so only a GPU workstation sees
      it (tests/test_cov_object_organelle_sam.py, and
      test_load_unet_model_loads_on_cpu_in_eval_mode, 2026-09-15).

    The previous version restored a session-wide warm ``cuda:0`` after
    every test, which fixed the first direction and CAUSED the second. It
    kept the cache warm to avoid re-probing, but a re-probe on a GPU whose
    context is already up costs about 0.025 ms (measured on the RTX 3090,
    2026-09-15); the expensive part is importing torch and starting CUDA,
    which the session-wide probe paid in every pytest process, even ones
    that never touch torch. Clearing costs nothing; a test pays the
    re-probe only if it asks, and it asks with its own patches in place.

    Within a test the cache still caches, so a test that relies on two
    calls agreeing is unaffected.
    """
    _forget_the_cached_accelerator()
    try:
        yield
    finally:
        _forget_the_cached_accelerator()


@pytest.fixture(autouse=True)
def _the_app_registry_is_left_as_it_was_found():
    """Undo a registration a test in plain ``tests/`` made.

    ``tests/qt/conftest.py`` has restored this since the leak was first found,
    and a conftest only covers the directory beneath it -- so the protection
    stopped at ``tests/qt/`` while NINE callers of
    ``spacr.qt.register_self_registering_modules()`` sit in plain ``tests/``.
    Nine apps join the registry when it runs, and every later test in the
    process saw a longer list than it saw alone.

    MEASURED 2026-09-13, each run in one process before
    ``tests/test_app_registry_parity.py`` and each making it fail:

        test_a_settings_api_link_lands_on_the_setting
        test_the_api_homepage_shows_the_module_structure
        test_the_readme_describes_the_build_that_ships
        test_user_facing_tone

    with ``FOLDED names apps that still have a registry row: ['control_chart',
    'feature_explorer', 'outliers', 'trellis']``. The parity file passes alone
    every time, which is why a per-file loop never found it and a batched
    sweep did.
    """
    try:
        from spacr.qt import app as app_mod
    except Exception:                                        # noqa: BLE001
        yield
        return
    from tests.app_registry_state import (
        app_registry_snapshot, restore_app_registry_to,
    )
    snapshot = app_registry_snapshot(app_mod)
    try:
        yield
    finally:
        restore_app_registry_to(app_mod, snapshot)


def _is_the_real_tracer(module) -> bool:
    """Is this ``spacr.flowview.trace`` itself, or a stand-in a test installed?

    Tests put stand-ins at that ``sys.modules`` key on purpose: a bare
    ``types.ModuleType("spacr.flowview.trace")`` with one attribute, or an
    object carrying only ``is_enabled``. Neither has a collector to protect,
    neither can be reloaded, and asking one for ``get_collector()`` raises.
    A real import has a ``__spec__``; ``ModuleType(...)`` built by hand does
    not, which is what separates the two without naming any test.
    """
    import types
    return (isinstance(module, types.ModuleType)
            and getattr(module, "__spec__", None) is not None
            and all(callable(getattr(module, name, None))
                    for name in ("get_collector", "enable", "disable",
                                 "is_enabled")))


@pytest.fixture(autouse=True)
def _the_flowview_collector_is_put_back():
    """Hand the next test the collector this one was given.

    AT THE ROOT, NOT IN ``tests/flowview/``, and that is the whole point. The
    leak was MEASURED in ``tests/flowview/`` -- seven errors reading
    ``'_Live' object has no attribute 'drain'`` -- but the tests that install
    a stub collector live in ``tests/qt/`` and plain ``tests/`` as well, and a
    conftest covers only the directory beneath it. A fixture in
    ``tests/flowview/conftest.py`` would make every test in that directory
    pass while leaving the files that actually leak unguarded.

    ``spacr.flowview.trace`` keeps ONE collector for the whole process and
    ``disable()`` does not put it back, so a test that installs a stub is
    choosing the collector for every test that runs after it, in every other
    file. monkeypatch does not cover it: the leak is a ``global`` assignment
    inside ``enable()``, and the test that produced the measured failure
    patches the FUNCTION rather than the module attribute.

    Teardown, not setup, and it asks ``sys.modules`` rather than importing:
    a session that never touches FlowView has no collector to protect and
    pays nothing.
    """
    from tests.flowview_trace_state import (
        flowview_trace_module,
        flowview_trace_snapshot,
        give_back_an_untraced_process,
        restore_flowview_trace_to,
    )

    before = flowview_trace_module()
    if not _is_the_real_tracer(before):
        before = None
    snapshot = flowview_trace_snapshot(before) if before is not None else None
    yield
    if before is not None:
        # RESTORE THE MODULE THAT WAS SNAPSHOTTED, not whatever sys.modules
        # holds now. A test that swaps a stand-in in through monkeypatch still
        # has it installed at this line whenever monkeypatch was first set up
        # by an earlier autouse fixture -- teardown runs in reverse, so that
        # monkeypatch undoes AFTER this one. Asking the stand-in for
        # get_collector() raised AttributeError in four tests on CI
        # (test_cov_r8_ml_flowview_gate x3, test_cov_r7_deep_spacr). The real
        # module is the one with state worth protecting, and it is still the
        # object snapshotted above.
        restore_flowview_trace_to(before, snapshot)
        return
    after = flowview_trace_module()
    if not _is_the_real_tracer(after):
        return
    if snapshot is None:
        # THIS test imported the tracer. There is no before to go back to, so
        # the import-time state is the only honest baseline -- otherwise the
        # next test snapshots this test's stub and every restore afterwards
        # faithfully puts the stub back.
        give_back_an_untraced_process(after)
        return
    restore_flowview_trace_to(after, snapshot)


@pytest.fixture(scope="session")
def api_catalogs():
    """The API catalogs, assembled for this session (item 710).

    They are no longer committed: ``tools/build_documentation_i18n.py
    --assemble`` builds them from the pinned translation memory and the
    reviewed records, and a test that reads the real catalogs reads that
    build. Assembled once per set of inputs and reused while the inputs are
    unchanged; a lock keeps parallel workers from building it twice. A
    memory that cannot be fetched fails the test rather than skipping it.
    """
    from filelock import FileLock

    tools = str(Path(__file__).resolve().parents[1] / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import build_documentation_i18n as builder

    builder.STATIC_API_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(str(builder.STATIC_API_DIR.parent / ".api-assemble.lock")):
        builder.assemble_api_catalogs(if_stale=True)
    return builder.STATIC_API_DIR


@pytest.fixture
def mask_archives_on_disk(monkeypatch):
    """Make the V1 normaliser write ``masks/*.npz`` archives, as plotting, timelapse and volumetric runs do.

    Item 987b builds ordinary runs' normalised batches in memory. A test about
    the archive file itself (its integrity checks, recovery, provenance or
    format) asks for the archive path with this fixture.
    """
    import spacr.io as _io

    monkeypatch.setattr(_io, "_mask_batches_stay_in_memory", lambda *a, **k: False)


def merged_field_arrays(src):
    """``{field file name: merged array}`` of a Mask run: the fov store (item 0aj), else merged/*.npy.

    Tests that check what Mask Generation merged read it through the shared
    reader, so they hold for the store and for older merged/ folders alike,
    in either project layout (``fov.ome.zarr`` and ``merged`` in v1,
    ``images/fov.ome.zarr`` and ``images/merged`` in v2).
    """
    from pathlib import Path

    import numpy as np

    from spacr.image_store import _is_merged_store, _list_fields, _read_field
    from spacr.project_layout import Layout, merged_dir

    store = Path(Layout.of(src).image_store("fov"))
    if _is_merged_store(store):
        return {name: _read_field(store / name) for name in sorted(_list_fields(store))}
    folder = Path(merged_dir(src))
    return {p.name: np.load(p) for p in sorted(folder.glob("*.npy"))
            if not p.name.startswith(".")}


@pytest.fixture
def replay_old_settings(monkeypatch):
    """Item 1053: let a test replay settings stamped older than the schema.

    The check refuses such settings unless replay is explicit. A test of an
    old era asks for the replay by using this fixture.
    """
    from spacr import settings as _settings

    real = _settings.check_settings_stamp

    def _replaying(settings, replay=None):
        return real(settings, True if replay is None else replay)

    monkeypatch.setattr(_settings, "check_settings_stamp", _replaying)


@pytest.fixture(autouse=True, scope="module")
def _plate_that_cuts_a_tile_on_purpose(request):
    """Modules built on the end-to-end OPS plate skip the raw preflight (items 1140b, 1214).

    That plate truncates one cycle-3 file on purpose to exercise the
    run-time failed-field path (1117), whose read reason these modules
    check; the preflight would exclude the file before it is read.
    ``tests/test_raw_integrity.py`` and ``tests/test_ops_raw_exclusion_1214.py``
    cover the preflight itself.
    """
    path = getattr(getattr(request, "module", None), "__file__", None)
    try:
        text = Path(path).read_text(encoding="utf-8") if path else ""
    except OSError:
        text = ""
    name = "test_the_ops_engine_runs_a_well_end_to_end"
    if name in text or (path and Path(path).stem == name):
        from spacr import ops_engine

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ops_engine, "_raw_exclusions", lambda *args, **kwargs: {})
            yield
    else:
        yield


@pytest.fixture(autouse=True, scope="module")
def _module_layout(request):
    """A test module that checks the v1 folders asks for them by name.

    Every new project is v2 (``project_layout.DEFAULT_NEW``). A module that
    asserts the v1 folders of a project (``stack/``, ``masks/``, the
    per-well OPS folders, ``<plate>/fov.ome.zarr``) sets
    ``SPACR_TEST_LAYOUT = "v1"`` at module level; this fixture then makes
    its projects v1 through the same environment variable users have. It
    is module-scoped so that module-scoped fixtures that build a project
    see it too.
    """
    wanted = getattr(request.module, "SPACR_TEST_LAYOUT", None)
    if not wanted:
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SPACR_OUTPUT_LAYOUT", str(wanted))
        yield
