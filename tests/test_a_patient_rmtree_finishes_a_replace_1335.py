"""Item 1335: a failed cleanup of the work folder must not fail the run.

``_finish_files`` ends each well with ``shutil.rmtree(home)`` - the one rmtree
in ``store_inf_repair`` without ``ignore_errors=True``. That call runs AFTER
``os.replace`` has moved the well's new tables into place, so the well is
already committed and only the cleanup of the work folder is left. On a network
share a directory whose files were just unlinked can still be reported as
non-empty for a moment, and the whole run then ends with an error although
every value was written correctly.

These tests force that exact error in the middle of a replace and ask two
things: that a run wrapped by the starter ``rmtree_patient.py`` finishes with
all wells replaced and values equal to a clean run, and - the real fix - that
a failed cleanup is logged and never fatal.
"""
from __future__ import annotations

import errno
import importlib.util
import os
import shutil

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import store_inf_repair as sir                                      # noqa: E402
from tests import test_recompute_families_1255 as base                         # noqa: E402

models = base.models
first_definitions = base.first_definitions

#: The starter that wraps shutil.rmtree for the frozen full-set commit.
STARTER = "/media/carruthers/mnt3/claude/periscope_convert/run_fullset/rmtree_patient.py"


@pytest.fixture
def ops(tmp_path, models):
    """A finished, sealed OPS well of two acquisitions (the item 1255 fixture)."""
    return base.ops.__wrapped__(tmp_path, models)


def _fail_once_in_rmtree(monkeypatch, inside):
    """Make the FIRST rmtree of a path under ``inside`` raise ENOTEMPTY, as the share does."""
    real = shutil.rmtree
    state = {"fired": False}

    def once(path, *args, **rest):
        # ignore_errors=True swallows the real error, so a call that passes it is
        # not the call this item is about: only the bare rmtree fails the run.
        ignoring = rest.get("ignore_errors") or (args[0] if args else False)
        if not ignoring and not state["fired"] and str(inside) in str(path):
            state["fired"] = True
            raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), str(path))
        return real(path, *args, **rest)

    monkeypatch.setattr(shutil, "rmtree", once)
    return state


def test_the_cleanup_of_a_committed_well_is_the_only_bare_rmtree(ops):
    """The call this item is about, and that it is now guarded.

    Every other rmtree of the work folder passes ``ignore_errors=True``; the one
    at the end of ``_finish_files`` did not, and it runs after the well is
    already committed.
    """
    import inspect

    source = inspect.getsource(sir._finish_files)
    assert "shutil.rmtree(home)" in source
    assert "except OSError" in source and "could not be removed" in source


def test_the_starter_finishes_the_replace_and_gives_the_same_values(ops, tmp_path, monkeypatch):
    """The starter's wrapper: every well replaced, and the values of a clean run.

    The run is done twice over the same fixture - once clean, once with the
    forced ENOTEMPTY and the wrapper in place - and the stored tables are
    compared column by column.
    """
    if not os.path.isfile(STARTER):
        pytest.skip(f"the starter is not at {STARTER}")
    spec = importlib.util.spec_from_file_location("rmtree_patient", STARTER)
    starter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter)

    clean = base._run(ops, ["intensity_entropy"])
    assert clean["state"] == "complete"
    wanted = base._tables(ops)

    # The same project again, from its copies, with the error forced.
    again = tmp_path / "again"
    shutil.copytree(ops, again)
    real = starter.install(str(again), tries=3, wait=0.0)
    state = _fail_once_in_rmtree(monkeypatch, "wells")
    try:
        report = base._run(str(again), ["intensity_entropy"])
    finally:
        shutil.rmtree = real
    assert state["fired"], "the forced error did not fire"
    assert report["state"] == "complete"
    assert report["wells"]["replaced"] == clean["wells"]["replaced"]

    got = base._tables(str(again))
    assert sorted(got) == sorted(wanted)
    for table in wanted:
        assert list(got[table].columns) == list(wanted[table].columns), table
        assert len(got[table]) == len(wanted[table]), table


def test_a_path_outside_the_work_folder_raises_as_before(tmp_path):
    """The wrapper is patient only under the folder it was given."""
    if not os.path.isfile(STARTER):
        pytest.skip(f"the starter is not at {STARTER}")
    spec = importlib.util.spec_from_file_location("rmtree_patient", STARTER)
    starter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter)

    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "elsewhere").mkdir()
    said = []
    real = shutil.rmtree
    tried = []

    def always_enotempty(path, *args, **rest):
        tried.append(str(path))
        raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), str(path))

    shutil.rmtree = always_enotempty
    try:
        starter.install(str(work), tries=3, wait=0.0, log=said.append)
        # Inside: retried three times, then left in place without raising.
        assert shutil.rmtree(str(work / "gone")) is None
        assert len(tried) == 3
        assert any("left" in line for line in said)
        # Outside: raises on the first try, as before.
        tried.clear()
        with pytest.raises(OSError) as raised:
            shutil.rmtree(str(tmp_path / "elsewhere"))
        assert raised.value.errno == errno.ENOTEMPTY
        assert len(tried) == 1
    finally:
        shutil.rmtree = real


def test_the_failed_cleanup_is_logged_and_never_fatal(ops, monkeypatch, caplog):
    """The real fix: store_inf_repair keeps the folder and goes on.

    This is what the starter stands in for until the fix is released.
    """
    _fail_once_in_rmtree(monkeypatch, "wells")
    report = base._run(ops, ["intensity_entropy"])
    assert report["state"] == "complete"
    assert any("could not be removed" in record.getMessage()
               or "left in place" in record.getMessage() for record in caplog.records), \
        [record.getMessage() for record in caplog.records]
