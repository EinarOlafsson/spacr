"""Item 1225: no pool takes its size from a bare core count or ``n_jobs=-1``.

New code that opens a pool must take the size from the module's setting
(``n_jobs``, ``n_workers``, ``max_workers``) through
:func:`spacr.resource_log._user_workers`. A bare ``cpu_count()`` in a pool's
arguments, or ``n_jobs=-1`` in a call, fails here. The allow list names each
exception and why.
"""
from __future__ import annotations

import ast
import pathlib

SPACR = pathlib.Path(__file__).resolve().parent.parent / "spacr"

POOLS = {"Pool", "ProcessPoolExecutor", "ThreadPoolExecutor", "Parallel",
         "_parallel_process_executor", "_parallel_thread_executor"}

WORKER_NAMES = {"n_jobs", "workers", "num_procs", "n_workers", "max_workers", "num_workers",
                "processes", "n_threads", "threads"}

#: (file, line text fragment) -> reason.
ALLOWED = {
    ("deep_spacr.py", "n_jobs = max(1, cpu_count() - 4)"):
        "n_jobs=None is the documented automatic value of the activation-map step",
    ("io.py", "n_jobs = max(1, cpu_count() - 1)"):
        "n_jobs=None is the documented automatic value of the cellpose dataset step",
    ("qt/widgets/qc_field_browser.py", "os.cpu_count()"):
        "GUI box: the user's number is clamped to the cores, never chosen for them",
    ("sequencing.py", "n_jobs or cpu_count()"):
        "n_jobs=None is the documented automatic value of barcode mapping (cpu_count - 3 first)",
    ("sim.py", "settings['max_workers'] or"):
        "max_workers=0 or None is the documented automatic value of the simulation",
    ("timelapse.py", "n_jobs = max(cpu_count() - 1, 1)"):
        "n_jobs=None is the documented automatic value of motility summaries",
    ("utils.py", "n_jobs = max(1, cpu_count() - 2)"):
        "n_jobs=None is the documented automatic value of adjust_cell_masks",
}


def _name(node):
    func = node.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def _has_core_count(node):
    if any(isinstance(sub, ast.Call) and _name(sub) == "_user_workers" for sub in ast.walk(node)):
        return False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _name(sub) in {"cpu_count", "sched_getaffinity"}:
            return True
    return False


def _breaches():
    found = []
    for path in sorted(SPACR.rglob("*.py")):
        rel = path.relative_to(SPACR).as_posix()
        if rel.startswith(("i18n", "qt/i18n_catalogs", "qt/widgets/fractal")):
            continue
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and _has_core_count(node.value) and any(
                    isinstance(t, ast.Name) and t.id in WORKER_NAMES for t in node.targets):
                found.append((rel, lines[node.lineno - 1].strip(), "worker count set from a core count"))
            if not isinstance(node, ast.Call):
                continue
            text = lines[node.lineno - 1].strip()
            if _name(node) in POOLS and any(_has_core_count(a) for a in
                                            list(node.args) + [k.value for k in node.keywords]):
                found.append((rel, text, "pool sized by a core count"))
            if _name(node) == "_guard_workers" and any(_has_core_count(a) for a in node.args):
                found.append((rel, text, "guard asked for a core count"))
            for keyword in node.keywords:
                value = keyword.value
                if keyword.arg in WORKER_NAMES and _has_core_count(value):
                    found.append((rel, text, "worker keyword set from a core count"))
                if (keyword.arg == "n_jobs" and isinstance(value, ast.UnaryOp)
                        and isinstance(value.op, ast.USub)
                        and isinstance(value.operand, ast.Constant) and value.operand.value == 1):
                    found.append((rel, text, "n_jobs=-1"))
    return found


def test_no_pool_is_sized_by_a_bare_core_count_or_minus_one():
    new = [b for b in _breaches()
           if not any(b[0] == f and fragment in b[1] for (f, fragment) in ALLOWED)]
    assert not new, ("a pool must take its size from the module's setting "
                     "(resource_log._user_workers); add to ALLOWED only with a reason:\n"
                     + "\n".join(f"{f}: {t}  [{why}]" for f, t, why in new))


def test_allow_list_entries_are_still_needed():
    live = _breaches()
    for (f, fragment), reason in ALLOWED.items():
        assert reason
        assert any(b[0] == f and fragment in b[1] for b in live), (f, fragment)
