"""PySide6 (Qt 6) desktop interface for spaCR.

Launch the application with ``spacr``, ``spacr-qt``,
``python -m spacr.qt`` or ``python -m spacr``. The last command also accepts
subcommands such as ``mask`` and ``measure`` to open a specific application
tab.

The interface uses ``theme.py`` for its palette and QSS stylesheet,
``widgets/`` for reusable widgets, ``screens/`` for application screens,
and ``app.py`` for the main window and QApplication bootstrap.
"""
from __future__ import annotations

import atexit
import os
import re
import sys

__all__ = ["run"]


def _keep_weakly_held_qt_wrappers_to_the_end() -> None:
    """Keep every weakly referenced Qt wrapper alive through finalization.

    Shiboken frees a wrapper without clearing the weak references to it when
    the wrapper goes during interpreter finalization: it checks
    ``Py_IsInitialized()``, which is already false while modules are being
    cleared. A ``WeakSet``, a list of ``weakref.ref`` or a watcher table
    that outlives the wrapper then reads freed memory when it is torn down.
    That was the rare SIGSEGV after the event loop had returned, and it
    happens on every exit under ``PYTHONMALLOC=debug`` (gdb:
    ``weakref_dealloc`` inside ``SbkDeallocQAppWrapper``, and inside
    ``spacr.qt.job_runner._LIVE_RUNNERS``). Hundreds of wrappers are weakly
    held at exit, so the holders cannot each be emptied by hand, and the
    interpreter refuses to clear the weak references of a live object.

    So the wrappers that are weakly held when the exit hooks run are given
    one reference that is never released: they are not deallocated during
    finalization, and every weak reference to them is torn down while they
    still exist. Their Qt objects are destroyed as before; only the Python
    wrappers' memory is left for the process exit to return. The
    application object itself is left out, so its teardown is unchanged.

    Registered with :mod:`atexit` when :mod:`spacr.qt` is first imported,
    before any of its modules registers an exit hook, so this runs after
    all of them.

    ``Py_IncRef`` is called through a prototype of this function's own, not
    through ``ctypes.pythonapi.Py_IncRef``: that object is shared by the
    whole process, and on macOS rubicon-objc (which wgpu imports for the 3-D
    viewer) sets its ``argtypes`` to ``POINTER(PyObject)``. The shared call
    then refused the ``py_object`` with ``ctypes.ArgumentError`` and no
    wrapper was kept, on every Mac session that had touched the 3-D viewer.
    """
    try:
        import ctypes
        import gc
        import weakref

        from PySide6.QtCore import QCoreApplication
        from shiboken6 import Shiboken
    except ImportError:
        return
    wrapper = Shiboken.Object
    kinds = {}
    kept = []
    gc.unfreeze()
    for candidate in gc.get_objects():
        kind = type(candidate)
        held = kinds.get(kind)
        if held is None:
            held = kinds[kind] = (issubclass(kind, wrapper) and not
                                  issubclass(kind, QCoreApplication))
        if held and weakref.getweakrefcount(candidate):
            kept.append(candidate)
    if kept:
        incref = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_IncRef", ctypes.pythonapi))
        incref(kept)


atexit.register(_keep_weakly_held_qt_wrappers_to_the_end)


def _quiet_best_effort_disconnects() -> None:
    """Keep a refused ``signal.disconnect`` as quiet as it was before PySide6 6.11.

    spaCR disconnects best-effort in about fifteen places -- a screen's
    closure leaving a process-wide signal, a filter that may already be gone
    -- each wrapped in ``try/except (RuntimeError, TypeError)`` because older
    PySide6 raised when the slot was not connected. 6.11 returns ``False``
    and emits ``RuntimeWarning: libpyside: Failed to disconnect ...``
    instead, which those handlers cannot catch, so the Data Manager alone
    printed it on every close (86 times in one test run) and it reached the
    console of a normal session. PySide6 6.10 warns the same way without
    the ``libpyside:`` prefix, so both spellings are matched; only that
    message is filtered.
    """
    import warnings

    warnings.filterwarnings("ignore", message=r"(?:libpyside: )?Failed to disconnect",
                            category=RuntimeWarning)


_quiet_best_effort_disconnects()

_VERSION_FLAGS = frozenset({"-v", "-version", "--version"})

#: Launch noise the user cannot act on, matched against Qt's own log lines.
#:
#: These do NOT come through Python's warning system, so
#: `warnings.filterwarnings` never sees them — they are written by Qt's
#: categorised logging, which is why they survived every filter in
#: `spacr/__init__.py`.
#:
#: * the OpenType line fires once per screen that lays out text in a script
#:   "Open Sans" has no table for. Qt falls back to a font that does and the
#:   text renders correctly; the message is a note, not a failure.
#: Lines that say nothing a user or a maintainer can act on.
#:
#: `addMetaMethod` WAS the third entry and has been REMOVED, because the
#: bug behind it is fixed rather than quiet. Recorded here because a line
#: that once needed filtering tends to get filtered again:
#:
#: `QEvent.ChildAdded` is delivered synchronously from inside the child's
#: C++ constructor, before Shiboken has registered the wrapper for the
#: Python class being built. A `ChildAdded` filter that called
#: `event.child()` there and KEPT the result minted a bare QWidget wrapper
#: that displaced the real one permanently -- taking the child's whole
#: dynamic metaobject with it, so its own signals became silent no-ops and
#: `findChildren()` by type could not see it. `_LateCaptionTranslator` in
#: `spacr/qt/screens/app_screen.py` did exactly that; it now defers on the
#: host instead. See Part 5 of
#: `tools/diagnose_pyside_slot_warning.py`, which reproduces both the
#: breakage and the fix without any spaCR code.
#:
#: IF THIS LINE COMES BACK, something is calling `event.child()` during
#: `ChildAdded` and holding it again. Find that, do not filter this.
#:
#: The FFmpeg line is Qt Multimedia introducing itself, once, the first time
#: the audio thread of :mod:`spacr.qt.sound` builds a sound effect -- which
#: only happens after the user has switched sound on. It names a library
#: version and asks nothing of anybody.
_QT_NOISE = re.compile(
    r"OpenType support missing for|"
    r"This plugin does not support (propagateSizeHints|raise)|"
    r"Using Qt multimedia with FFmpeg version"
)

#: The inotify line, which is somebody else's problem and says so badly.
#:
#: Qt reports it as "No space left on device", which reads as a full disk and
#: is not: ENOSPC from `inotify_add_watch` means the per-user WATCH limit is
#: exhausted, not the filesystem. On the machine this was reported from,
#: `fs.inotify.max_user_watches` was 65,536 with 65,434 already taken --
#: 45,078 by syncthing and 20,019 by VS Code. spaCR held none of them.
#:
#: It fires twice at every start, so it is filtered; but it is explained
#: once rather than dropped, because a user who sees inotify failures in one
#: application is about to see them in others.
_QT_INOTIFY = re.compile(r"inotify_add_watch.*No space left on device")

_SAID_IT_ONCE = False



def _after(msec: int, owner, callback):
    """Call ``callback`` once after ``msec`` milliseconds unless ``owner`` is deleted first.

    ``QTimer.singleShot(msec, owner, callable)`` is not accepted by the oldest
    PySide6 spaCR supports (6.6), which only takes an owner with a slot name.
    This builds the same behaviour from a single-shot timer parented to
    ``owner``: deleting ``owner`` deletes the timer, so the call never runs
    against a destroyed widget.

    :param msec: delay in milliseconds.
    :param owner: the ``QObject`` whose lifetime bounds the call.
    :param callback: the function to call, with no arguments.
    :returns: the started ``QTimer``, or ``None`` when ``owner`` is already
        gone. A callback that reschedules itself -- a poll waiting on a worker
        thread -- can run once more while its widget is being torn down, and
        a ``QTimer`` parented to a deleted object crashes PySide
        (``Sbk_QTimer_Init``, macOS acceptance 2026-10-19).

    The callback is released after the timer's signal has returned, never
    inside it: a callback holding the last reference to a Python-owned
    ``owner`` would otherwise delete ``owner``, and with it the emitting
    timer, in the middle of the emission (a segfault in ``processEvents``).
    """
    from functools import partial

    from PySide6.QtCore import QTimer
    from shiboken6 import isValid

    if owner is None or not isValid(owner):
        return None
    timer = QTimer(owner)
    timer.setSingleShot(True)
    timer.timeout.connect(partial(_fire_after, timer, [callback]))
    timer.start(int(msec))
    return timer


def _fire_after(timer, box) -> None:
    """Run the callback held in ``box`` once, then let it go outside ``timer``'s emission.

    :param timer: the single-shot timer that fired; it is deleted later.
    :param box: a one-item list with the callback, emptied on the first call.
    """
    from functools import partial

    from PySide6.QtCore import QTimer

    timer.deleteLater()
    if not box:
        return
    callback = box.pop()
    try:
        callback()
    finally:
        QTimer.singleShot(0, partial(_release_after_callback, callback))


def _release_after_callback(callback) -> None:
    """Hold ``callback`` until a later event-loop turn drops it; does nothing else.

    :param callback: the spent callback whose references are released here.
    """

def _explain_the_inotify_line() -> None:
    """Say what ENOSPC from inotify really means, once per process."""
    global _SAID_IT_ONCE
    if _SAID_IT_ONCE or not sys.platform.startswith("linux"):
        return
    _SAID_IT_ONCE = True
    from pathlib import Path
    from .i18n import tr

    try:
        current = int(Path("/proc/sys/fs/inotify/max_user_watches").read_text(encoding="utf-8").strip())
        if current <= 0:
            raise ValueError
        limit = max(524288, current * 2)
    except (OSError, ValueError):
        limit = None
    prepare = ""
    if limit is None:
        prepare = ("spacr_watch_limit=$(sysctl -n fs.inotify.max_user_watches) &&\n"
                   "spacr_watch_limit=$((spacr_watch_limit > 262144 ? spacr_watch_limit * 2 : 524288)) &&\n")
        assignment = '"fs.inotify.max_user_watches=$spacr_watch_limit"'
    else:
        assignment = f"'fs.inotify.max_user_watches={limit}'"
    temporary = prepare + "sudo sysctl -w " + assignment
    persistent = (prepare + "printf '%s\\n' " + assignment
                  + " | sudo tee /etc/sysctl.d/90-spacr-inotify.conf &&\n"
                  + "sudo sysctl -p /etc/sysctl.d/90-spacr-inotify.conf")
    print(
        tr("Linux has run out of inotify FILE WATCHES, not disk space. Applications may stop noticing file changes."),
        "\n\n" + tr("Temporary increase until reboot:"),
        "\n" + temporary,
        "\n\n" + tr("Persistent increase (requires sudo):"),
        "\n" + persistent,
        "\n\n" + tr("Closing file-watching applications releases their watches. Rebooting clears all watches, but applications can use them again. Restarting does not increase the configured limit. Restart affected applications after increasing the limit. inotify is Linux-only, including Linux environments such as WSL. spaCR does not run these commands."),
        file=sys.stderr)


def _say_when_running_translated() -> None:
    """Name Rosetta at launch: a user who never runs the doctor still learns
    that this Apple Silicon Mac is running spaCR as Intel code."""
    from ..accelerator import _ROSETTA_FIX, _rosetta_translated

    if _rosetta_translated():
        print(
            "Note: this Python is an Intel (x86_64) build running under "
            "Rosetta 2 on Apple Silicon, so spaCR and every library it uses "
            "are emulated and torch is capped at 2.2.2. "
            + _ROSETTA_FIX,
            file=sys.stderr)


def _quiet_vispy_logging() -> None:
    """Stop vispy narrating the backdrop into the terminal.

    It logs a WARNING for every uniform a linked program has not been given
    and for each shader it recompiles, once per DRAW -- sixty lines a second
    behind a window nobody is debugging. The messages are about a decoration
    and reach a user who did not ask for them.

    ERROR is still let through: a shader that will not compile is a backdrop
    that will not draw, and that is worth saying.
    """
    import logging

    for name in ("vispy", "vispy.gloo", "vispy.app"):
        try:
            logging.getLogger(name).setLevel(logging.ERROR)
        except Exception:                                    # noqa: BLE001
            continue
    try:
        from vispy import set_log_level

        set_log_level("error")
    except Exception:                                        # noqa: BLE001
        pass


def _install_quiet_qt_logging() -> None:
    """Drop known-harmless Qt log lines, pass everything else through.

    Deliberately a filter rather than a blanket mute: a Qt warning about a
    real problem — a missing plugin, a failed shader, an invalid pixmap — is
    often the only clue there is, and swallowing the category wholesale is how
    that clue gets lost.
    """
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except Exception:
        return

    def handler(mode, context, message):
        """Drop Qt's known-noisy messages and pass the rest through."""
        if _QT_NOISE.search(message or ""):
            return
        if _QT_INOTIFY.search(message or ""):
            _explain_the_inotify_line()
            return
        stream = sys.stderr
        label = {
            QtMsgType.QtDebugMsg: "Qt debug",
            QtMsgType.QtInfoMsg: "Qt info",
            QtMsgType.QtWarningMsg: "Qt warning",
            QtMsgType.QtCriticalMsg: "Qt critical",
            QtMsgType.QtFatalMsg: "Qt fatal",
        }.get(mode, "Qt")
        print(f"{label}: {message}", file=stream)
        if "cannot be started from another thread" in (message or "") or \
                "cannot be stopped from another thread" in (message or "") or \
                "Cannot create children for a parent" in (message or ""):
            try:
                import logging
                import threading
                import traceback

                logging.getLogger("spacr.qt").warning(
                    "The Python stack at that warning (thread %r):\n%s",
                    threading.current_thread().name,
                    "".join(traceback.format_stack()[:-1]))
            except Exception:
                pass
        try:
            import logging

            logging.getLogger("spacr.qt").log(
                {QtMsgType.QtDebugMsg: logging.DEBUG,
                 QtMsgType.QtInfoMsg: logging.INFO,
                 QtMsgType.QtWarningMsg: logging.WARNING,
                 QtMsgType.QtCriticalMsg: logging.ERROR,
                 QtMsgType.QtFatalMsg: logging.CRITICAL}.get(
                     mode, logging.WARNING),
                "%s: %s", label, message)
        except Exception:
            pass

    qInstallMessageHandler(handler)


#: Third-party warnings a spaCR user cannot act on, as
#: ``(message regex, module regex)``. Unlike :data:`_QT_NOISE` these DO come
#: through Python's warning system, so a filter is the right tool — but a
#: filter written carelessly is how a real warning gets lost, so both halves
#: of each entry are deliberate:
#:
#: * the message pattern is NOT anchored. ``warnings.filterwarnings``
#:   matches ``message`` with ``re.match``, so a filter written against the
#:   sentence a user quoted out of a traceback misses the same notice from a
#:   build that prefixes it. Every pattern here begins with ``.*`` on
#:   purpose.
#: * the module pattern IS present, and it is the raising frame's DOTTED
#:   ``__name__`` — ``warnings.warn`` reads ``globals()["__name__"]``, so a
#:   pattern written against ``cellpose/dynamics.py`` (the path a traceback
#:   shows) matches nothing at all. It is also matched with ``re.match``,
#:   hence the explicit ``(\.|$)`` rather than a bare prefix that would also
#:   catch a ``cellpose_something`` package. Scoping to the library keeps
#:   "ignore this sentence" from also swallowing the same sentence raised by
#:   spaCR's own code.
#:
#: The single entry: Cellpose 4 builds a sparse COO tensor in ``dynamics.py``
#: for every mask it makes, and torch notes that invariant checking is off.
#: It names a torch internal, it fires on the first mask of every run, and
#: there is nothing a spaCR user can do about it.
_LIBRARY_NOISE: tuple[tuple[str, str], ...] = (
    (r".*[Ss]parse invariant checks are implicitly disabled",
     r"cellpose(\.|$)"),
)


def _quiet_library_warnings() -> None:
    """Ignore :data:`_LIBRARY_NOISE`, and nothing else, for this process.

    ``spacr/__init__.py`` installs the same rule at import, which is what a
    headless ``spacr-run`` or a spawned worker gets, so on a clean launch
    this finds the filter already in place and does nothing. That is the
    intended steady state. What it is for is the case where it is *not*
    already in place: ``warnings.filters`` is process-global mutable state
    and anything the launcher imports may reset it, and a screen that calls
    ``warnings.resetwarnings()`` instead of ``catch_warnings()`` would
    otherwise leave the rest of the session noisy. Re-asserting at launch
    costs nothing and is the same shape as the two quieters beside it.

    Idempotent, and it has to be: ``warnings.filterwarnings`` prepends
    unconditionally, so a function called on every ``run()`` — which the
    test suite drives repeatedly in one process — would otherwise grow
    ``warnings.filters`` without bound.
    """
    import warnings

    for message, module in _LIBRARY_NOISE:
        if any(action == "ignore" and category is UserWarning
               and getattr(msg_re, "pattern", None) == message
               and getattr(mod_re, "pattern", None) == module
               for action, msg_re, category, mod_re, _lineno
               in warnings.filters):
            continue
        warnings.filterwarnings(
            "ignore", message=message, category=UserWarning, module=module)


def _quiet_gtk_accessibility() -> None:
    """Stop GTK printing "Not loading module atk-bridge" on every window.

    Qt's GTK platform theme pulls in GTK, which then reports that the AT-SPI
    bridge is built in and need not be loaded as a module. It is written to
    stderr by GTK itself in C, so neither Python's warning filters nor a Qt
    message handler can reach it — the only lever is the environment variable
    GTK reads before it decides, and it has to be set before GTK loads.

    Only set when absent, so a user who deliberately wants the bridge (a
    screen-reader setup) is not overridden.
    """
    os.environ.setdefault("NO_AT_BRIDGE", "1")

_QT_EXTRA_MODULES = frozenset({"PySide6", "shiboken6", "qtawesome"})

_QT_MISSING_MESSAGE = """\
spaCR's graphical interface cannot import a required Qt dependency
(missing module: {module}).

Install it with:

    python -m pip install spacr

Then run `spacr` again.

No display available? Run the pipelines without opening the desktop interface:

    spacr-run --list\
"""


def _missing_qt_extra(exc: ImportError) -> str | None:
    """Identify the known Qt module whose absence raised ``exc``.

    PySide6 and qtawesome are core dependencies; shiboken6 is PySide6's
    binding runtime. Only failures naming one of these modules count.
    Anything else is a genuine bug inside the GUI package and must keep its
    traceback rather than be reported as a missing install.

    Args:
        exc: The ``ImportError`` raised while importing :mod:`spacr.qt.app`.

    Returns:
        The top-level module name to name in the install hint, or ``None``
        when ``exc`` is unrelated to these Qt dependencies.
    """
    root = (getattr(exc, "name", None) or "").split(".", 1)[0]
    if root in _QT_EXTRA_MODULES:
        return root
    text = str(exc)
    for module in sorted(_QT_EXTRA_MODULES):
        if module in text:
            return module
    return None


def _prefer_a_context_the_shaders_can_run_on() -> None:
    """Ask for XWayland when the session is Wayland, before Qt starts.

    MEASURED, and confirmed by the person running it. On a native Wayland
    session Qt hands vispy an OpenGL ES context; vispy compiles the fractal
    shaders as desktop GLSL 120, and ES answers "unsupported version 120",
    so the backdrop never draws a frame. The identical code under ``xcb``
    gets a GLX context and draws with no errors at all.

    Nothing in spaCR changed when this started happening -- the session
    did. So this is not a workaround for a bug in the backdrop; it is
    asking for the context the backdrop has always needed.

    Only when the caller has expressed no preference of their own. An
    explicit QT_QPA_PLATFORM is always honoured, including a deliberate
    ``wayland`` by someone who would rather have no backdrop than
    XWayland, and the variable is left alone when there is no X server to
    fall back to.
    """
    import os

    if os.environ.get("QT_QPA_PLATFORM"):
        return
    if not (os.environ.get("WAYLAND_DISPLAY")
            or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"):
        return
    if not os.environ.get("DISPLAY"):
        return
    os.environ["QT_QPA_PLATFORM"] = "xcb"


def _windows_font_folder(environ=None, *, windows=None) -> str:
    """The system font folder of a Windows ``environ``, or ``""`` elsewhere.

    :param environ: the environment to read; this process's by default.
    :param windows: whether to answer for Windows; this system by default.
    :returns: ``%WINDIR%\\Fonts`` (or ``%SystemRoot%\\Fonts``), else ``""``.
    """
    import ntpath

    environ = os.environ if environ is None else environ
    if not (os.name == "nt" if windows is None else windows):
        return ""
    root = environ.get("WINDIR") or environ.get("SystemRoot") or ""
    return ntpath.join(root, "Fonts") if root else ""


def _give_offscreen_qt_the_windows_fonts(environ=None, *, windows=None) -> str:
    """Point off-screen Qt on Windows at the system fonts, before Qt starts.

    The offscreen platform plugin reads fonts only from ``QT_QPA_FONTDIR``
    (or Qt's own ``lib/fonts``), never from the Windows font service, so on
    Windows its font database is empty and every family renders as one
    fallback face. Linux and macOS find their fonts without it. A folder the
    caller already chose is kept.

    :param environ: the environment to update; this process's by default.
    :param windows: whether to act as on Windows; this system by default.
    :returns: the folder now set, or ``""`` when nothing was changed.
    """
    environ = os.environ if environ is None else environ
    platform = str(environ.get("QT_QPA_PLATFORM", "")).strip().lower()
    if not platform.startswith("offscreen") or environ.get("QT_QPA_FONTDIR"):
        return ""
    folder = _windows_font_folder(environ, windows=windows)
    if not folder or not os.path.isdir(folder):
        return ""
    environ["QT_QPA_FONTDIR"] = folder
    return folder


_X11_LIBRARIES = (
    ("libxcb-cursor.so.0", "xcb-util-cursor", "libxcb-cursor0"),
    ("libxcb-icccm.so.4", "xcb-util-wm", "libxcb-icccm4"),
    ("libxcb-image.so.0", "xcb-util-image", "libxcb-image0"),
    ("libxcb-keysyms.so.1", "xcb-util-keysyms", "libxcb-keysyms1"),
    ("libxcb-render-util.so.0", "xcb-util-renderutil", "libxcb-render-util0"),
    ("libxcb-util.so.1", "xcb-util", "libxcb-util1"),
    ("libxkbcommon.so.0", "libxkbcommon", "libxkbcommon0"),
    ("libxkbcommon-x11.so.0", "libxkbcommon", "libxkbcommon-x11-0"),
)

_X11_RELAUNCH_FLAG = "SPACR_X11_LIBRARIES_RELAUNCHED"

_SYSTEM_LIBRARY_DIRS = (
    "/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib",
    "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
    "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu",
)

_X11_MISSING_MESSAGE = """\
spaCR cannot open its window: Qt's X11 (xcb) display plugin needs {libraries},
which this machine does not have.

Install them into this conda or mamba environment (no root needed):

    mamba install -c conda-forge {conda_packages}

or, with administrator rights, system-wide:

    sudo apt install {apt_packages}

Then run `spacr` again. The pipelines run without a window: `spacr-run --list`.\
"""


def _qt_will_use_xcb(environ=None, *, linux=None) -> bool:
    """Whether Qt is about to load its X11 (xcb) platform plugin.

    :param environ: the environment to read; this process's by default.
    :param linux: whether to answer for Linux; this system by default.
    :returns: ``True`` on Linux when ``QT_QPA_PLATFORM`` names ``xcb`` first,
        or names nothing and an X display is set. Without one Qt has no X
        server to connect to, and says so itself.
    """
    environ = os.environ if environ is None else environ
    if not (sys.platform.startswith("linux") if linux is None else linux):
        return False
    platform = str(environ.get("QT_QPA_PLATFORM", "")).strip().lower()
    if platform:
        return platform.split(";", 1)[0].split(":", 1)[0].strip() == "xcb"
    return bool(environ.get("DISPLAY"))


def _qt_library_dirs() -> list[str]:
    """The folders Qt's own xcb library finds its dependencies in.

    A pip PySide6 keeps Qt in ``PySide6/Qt/lib`` and a conda-forge one in
    the environment's ``lib``; either way the library looks beside itself.
    """
    import importlib.util

    candidates = []
    try:
        spec = importlib.util.find_spec("PySide6")
    except (ImportError, ValueError):
        spec = None
    for location in (getattr(spec, "submodule_search_locations", None) or ()):
        candidates.append(os.path.join(location, "Qt", "lib"))
    candidates.append(os.path.join(sys.prefix, "lib"))
    return [folder for folder in candidates
            if os.path.isfile(os.path.join(folder, "libQt6XcbQpa.so.6"))]


def _loader_cache() -> frozenset | None:
    """The library names the system loader's cache knows, from ``ldconfig -p``.

    :returns: the names, or ``None`` when no ``ldconfig`` answers.
    """
    import shutil
    import subprocess

    for program in ("/sbin/ldconfig", "/usr/sbin/ldconfig",
                    shutil.which("ldconfig")):
        if not program or not os.path.isfile(program):
            continue
        try:
            listing = subprocess.run(
                [program, "-p"], capture_output=True, text=True,
                timeout=10, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        names = frozenset(line.split()[0] for line in listing.splitlines()
                          if "=>" in line and line.split())
        if names:
            return names
    return None


def _missing_x11_libraries(environ=None, *, qt_dirs=None, cache=None,
                           system_dirs=_SYSTEM_LIBRARY_DIRS) -> list[tuple]:
    """The rows of :data:`_X11_LIBRARIES` that Qt's xcb plugin cannot load.

    A library counts as found in ``LD_LIBRARY_PATH``, beside Qt's own
    libraries, or in the system loader's cache. The executable's own search
    path does not count: a conda Python finds libraries in its environment
    that Qt's plugin, which carries its own search path, never looks at.

    :param environ: the environment to read; this process's by default.
    :param qt_dirs: Qt's library folders; found when omitted.
    :param cache: the loader cache's names; read when omitted, and the
        standard system folders are searched when there is none.
    :returns: the missing rows, in table order.
    """
    environ = os.environ if environ is None else environ
    folders = [part for part in str(environ.get("LD_LIBRARY_PATH", "")).split(":")
               if part]
    folders.extend(_qt_library_dirs() if qt_dirs is None else qt_dirs)
    if cache is None:
        cache = _loader_cache()
    if cache is None:
        folders.extend(system_dirs)
        cache = frozenset()
    return [row for row in _X11_LIBRARIES
            if row[0] not in cache
            and not any(os.path.isfile(os.path.join(folder, row[0]))
                        for folder in folders)]


def _conda_library_dirs(environ=None) -> list[str]:
    """The ``lib`` folders of the active conda or mamba environment.

    :param environ: the environment to read; this process's by default.
    """
    environ = os.environ if environ is None else environ
    roots = [environ.get("CONDA_PREFIX", "")]
    if os.path.isdir(os.path.join(sys.prefix, "conda-meta")):
        roots.append(sys.prefix)
    found = []
    for root in roots:
        folder = os.path.join(root, "lib") if root else ""
        if folder and os.path.isdir(folder) and folder not in found:
            found.append(folder)
    return found


def _relaunch_with_conda_x11_libraries(missing, environ=None, *,
                                       execv=None) -> bool:
    """Start this command again with the environment's ``lib`` on the path.

    The dynamic loader reads ``LD_LIBRARY_PATH`` once, when the process
    starts, so setting it now would not reach Qt's plugin; the process is
    replaced by a fresh copy of itself instead. It happens at most once: the
    copy carries :data:`_X11_RELAUNCH_FLAG` and never relaunches again.

    :param missing: rows from :func:`_missing_x11_libraries`.
    :param environ: the environment to change; this process's by default.
    :param execv: the replacement call; :func:`os.execv` by default.
    :returns: ``False`` when no environment folder holds a missing library,
        this is already the relaunched copy, or the relaunch failed and the
        environment was put back. A real relaunch never returns.
    """
    environ = os.environ if environ is None else environ
    if environ.get(_X11_RELAUNCH_FLAG):
        return False
    folder = next((candidate for candidate in _conda_library_dirs(environ)
                   if any(os.path.isfile(os.path.join(candidate, row[0]))
                          for row in missing)), "")
    if not folder:
        return False
    current = environ.get("LD_LIBRARY_PATH")
    environ["LD_LIBRARY_PATH"] = folder + (":" + current if current else "")
    environ[_X11_RELAUNCH_FLAG] = "1"
    arguments = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
    arguments[0] = sys.executable
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        (os.execv if execv is None else execv)(sys.executable, arguments)
    except OSError:
        environ.pop(_X11_RELAUNCH_FLAG, None)
        if current is None:
            environ.pop("LD_LIBRARY_PATH", None)
        else:
            environ["LD_LIBRARY_PATH"] = current
        return False
    return True


def _x11_library_message(missing) -> str:
    """The instructions printed when Qt's xcb plugin cannot be loaded.

    :param missing: rows from :func:`_missing_x11_libraries`.
    """
    conda = list(dict.fromkeys(row[1] for row in missing))
    apt = list(dict.fromkeys(row[2] for row in missing))
    return _X11_MISSING_MESSAGE.format(
        libraries=", ".join(row[0] for row in missing),
        conda_packages=" ".join(conda), apt_packages=" ".join(apt))


def _check_the_x11_libraries(environ=None, *, linux=None, execv=None) -> int:
    """Make sure Qt's X11 plugin can load before Qt tries and aborts.

    Without ``libxcb-cursor.so.0`` and its neighbours Qt prints a fatal error
    and the process dies on SIGABRT, leaving a core dump and nothing to act
    on. A missing library that the active conda environment holds is fixed
    by one relaunch; otherwise one message names what to install. This is a
    known environment problem, so it is logged and never reported as a crash.

    :param environ: the environment to read; this process's by default.
    :param linux: whether to answer for Linux; this system by default.
    :param execv: passed to :func:`_relaunch_with_conda_x11_libraries`.
    :returns: ``0`` when Qt may start, else ``1`` after the message.
    """
    import logging

    environ = os.environ if environ is None else environ
    try:
        if not _qt_will_use_xcb(environ, linux=linux):
            return 0
        missing = _missing_x11_libraries(environ)
        if not missing:
            return 0
        if _relaunch_with_conda_x11_libraries(missing, environ, execv=execv):
            return 0
    except Exception:
        logging.getLogger("spacr.qt").debug(
            "could not check the X11 libraries", exc_info=True)
        return 0
    logging.getLogger("spacr.qt").info(
        "known environment problem, not a crash: Qt's xcb plugin is missing %s",
        ", ".join(row[0] for row in missing))
    print(_x11_library_message(missing), file=sys.stderr)
    return 1


def run_without_setup(argv: list[str] | None = None) -> int:
    """Launch the GUI without the first-run setup screen.

    The `spacr-server` command. Identical to :func:`run` except that the
    setup slides are never offered, which is what a launch with nobody in
    front of it needs: the screen is modal and is now the first thing a
    launch draws, so an unattended job on a profile that has never answered
    would sit on an invisible dialog until it was killed.

    The same thing can be said to `spacr` itself with ``--no-setup`` or
    ``SPACR_NO_SETUP=1``; this exists so that a job script does not have to
    remember either.
    """
    _prefer_a_context_the_shaders_can_run_on()
    import sys as _sys

    argv = list(_sys.argv[1:] if argv is None else argv)
    return run(["--no-setup", *argv])


def run(argv: list[str] | None = None) -> int:
    """Launch the Qt GUI. Public entry point used by both `spacr-qt` and
    `python -m spacr.qt`.

    Args:
        argv: Optional CLI arguments. The first positional element,
              if present, opens directly into that app screen key
              (e.g. `spacr-qt mask`).

    Returns:
        The exit code returned by `QApplication.exec()`, ``0`` for a
        version-only invocation, or ``1`` when the required Qt dependency
        cannot be imported.
    """
    _prefer_a_context_the_shaders_can_run_on()
    _give_offscreen_qt_the_windows_fonts()
    if argv is None:
        argv = sys.argv[1:]

    if argv and argv[0] == "store":
        from ..cli_store import main as store_main

        return store_main(list(argv[1:]))

    if argv and argv[0] == "ops":
        from ..cli_store import ops_main

        return ops_main(list(argv[1:]))

    if argv and argv[0] == "check-raw":
        from ..raw_integrity import check_raw_main

        return check_raw_main(list(argv[1:]))

    if argv and argv[0] == "check-store":
        from ..store import check_store_main

        return check_store_main(list(argv[1:]))

    if argv and argv[0] == "store-diff":
        from ..store import store_diff_main

        return store_diff_main(list(argv[1:]))

    if list(argv[:2]) == ["convert", "sbs-to-zarr"]:
        from ..ops_engine import sbs_to_zarr_main

        return int(sbs_to_zarr_main(list(argv[2:])))

    if argv and argv[0] == "audit-annotations":
        from ..annotation_audit import main as audit_main

        return int(audit_main(list(argv[1:])))

    if argv and argv[0] == "crops":
        from ..crops import crops_main

        return int(crops_main(list(argv[1:])))

    if argv and argv[0] == "relocate-record":
        from ..well_relocation import relocate_record_main

        return int(relocate_record_main(list(argv[1:])))

    if argv and argv[0] == "run":
        from ..cli_run import main as run_main

        return run_main(list(argv[1:]))

    if argv and argv[0] == "migrate":
        from ..cli_migrate import main as migrate_main

        return migrate_main(list(argv[1:]))

    if argv and argv[0] == "embed-bench":
        from ..embedder_bench import main as embed_bench_main

        return embed_bench_main(list(argv[1:]))

    from . import timing as _timing

    _timing.begin()

    _quiet_gtk_accessibility()
    _install_quiet_qt_logging()
    _preferences = sys.modules.get(f"{__name__}.preferences")
    if _preferences is None or not _preferences.in_safe_mode():
        _quiet_vispy_logging()
    _quiet_library_warnings()

    if len(argv) == 1 and argv[0] in _VERSION_FLAGS:
        from spacr.version import get_version

        print(get_version())
        return 0

    _say_when_running_translated()

    if _check_the_x11_libraries():
        return 1

    try:
        from .app import launch
    except ImportError as exc:
        module = _missing_qt_extra(exc)
        if module is None:
            raise
        print(_QT_MISSING_MESSAGE.format(module=module), file=sys.stderr)
        return 1

    register_self_registering_modules()

    preferences = sys.modules.get(f"{__name__}.preferences")
    if preferences is not None and preferences.in_safe_mode():
        return launch(argv)

    from ..figure_font import _open_sans_is_the_default

    with _open_sans_is_the_default():
        return launch(argv)


#: Modules that own an app and register it through
#: :func:`spacr.qt.app.register_app` from their own file, rather than through
#: a row written into ``app.py``. Each exposes a zero-argument, idempotent
#: ``register()``.
#:
#: :func:`register_self_registering_modules` walks this list, and :func:`run`
#: calls it between ``from .app import launch`` and the call to it — and that
#: position is the whole point. ``app.py`` is fully executed by then, so
#: ``register_app`` exists to be imported; and ``MainWindow.__init__`` has
#: not run yet, so the menu bar, the sidebar and Home have not yet read the
#: registry. A module registering any earlier — from ``widgets/__init__.py``,
#: say, which ``app.py`` itself imports on its 39th line — finds
#: ``spacr.qt.app`` half-initialised and can register nothing.
#:
#: MOST OF THESE ARE NOT IMPORTED AT LAUNCH ANY MORE, and the list is still
#: the place a module asks to be registered. A module that declares its row
#: in :data:`spacr.qt.app_catalog.DECLARED_APPS` is registered FROM THAT ROW:
#: the registry gets the key, the name, the sentence, the section and the
#: stage, and the module — with pandas, scipy and sklearn behind it — is
#: imported the first time somebody opens the app. What is still imported
#: here is the handful below that do real work at registration and cannot be
#: reduced to a row: they wrap other screens' factories, install hooks, or
#: reassess what is already in the registry.
SELF_REGISTERING_MODULES = (
    "spacr.qt.widgets.feature_dictionary",
    "spacr.qt.chaining",
    "spacr.qt.prerun",
    "spacr.qt.screens.run_compare",
    "spacr.qt.screens.investigate_hit",
    "spacr.qt.screens.trellis",
    "spacr.qt.screens.gate_editor",
    "spacr.qt.screens.feature_explorer",
    "spacr.qt.screens.outliers",
    "spacr.qt.screens.dose_response",
    "spacr.qt.screens.embeddings",
    "spacr.qt.screens.control_chart",
    "spacr.qt.screens.project_browser",
    "spacr.qt.resource_cleanup",
    "spacr.qt.maturity",
)


def register_self_registering_modules() -> tuple[str, ...]:
    """Register every app in :data:`SELF_REGISTERING_MODULES`.

    A row whose registration is pure metadata is taken from
    :data:`spacr.qt.app_catalog.DECLARED_APPS` and its module is NOT imported:
    the registry learns the key, the name, the sentence, the section and the
    stage from the table, and the screen's own code — with pandas, scipy and
    sklearn behind it — waits until somebody opens the app. Only a module that
    does real work at registration is imported here, which is the handful that
    wrap other screens' factories or reassess what is already registered.

    Idempotent — every ``register()`` is written to be safe to call twice, so
    a second launch in one process (the test suite does this) does not raise
    on a duplicate app key.

    One module's failure costs that module's app and nothing else: an
    optional panel must never stop the GUI from starting.

    :returns: the module names that registered without raising, declared and
        imported alike. A declared row that was already in the registry counts
        as registered — the caller asked for the app to exist, and it does.
    """
    import importlib
    import logging

    from .app_catalog import declared_for, register_declared

    registered: list[str] = []
    for name in SELF_REGISTERING_MODULES:
        try:
            if declared_for(name) is not None:
                register_declared(name)
            else:
                importlib.import_module(name).register()
        except Exception:
            logging.getLogger("spacr.qt").exception(
                "Could not register the app owned by %s", name)
        else:
            registered.append(name)
    return tuple(registered)
