"""spacr.queue_lock: one exclusive lock holder, on POSIX and on Windows."""
import sys
import types

from spacr.queue_lock import QueueLock


def test_a_second_lock_object_cannot_take_a_held_lock(tmp_path):
    path = tmp_path / "q" / "queue.lock"
    first, second = QueueLock(str(path)), QueueLock(str(path))
    assert first.acquire() and first.acquire()
    assert not second.acquire()
    assert first.owner_pid().isdigit()
    first.release()
    assert second.acquire()
    second.release()


def test_windows_takes_a_one_byte_msvcrt_lock_at_the_start(tmp_path, monkeypatch):
    calls = []

    def locking(fd, mode, size):
        calls.append((mode, size))
        if len(calls) > 1:
            raise OSError("locked")

    fake = types.SimpleNamespace(LK_NBLCK=2, locking=locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    import os

    import spacr.queue_lock as queue_lock

    class _WindowsOs:
        name = "nt"

        def __getattr__(self, attribute):
            return getattr(os, attribute)

    monkeypatch.setattr(queue_lock, "os", _WindowsOs())
    path = tmp_path / "queue.lock"
    first, second = QueueLock(str(path)), QueueLock(str(path))
    assert first.acquire()
    assert not second.acquire()
    assert calls == [(2, 1), (2, 1)]
    first.release()


def test_held_by_other_and_an_unreadable_owner(tmp_path, monkeypatch):
    path = tmp_path / "queue.lock"
    assert not QueueLock.held_by_other(str(path))
    assert QueueLock(str(path)).owner_pid() == "?"
    holder = QueueLock(str(path))
    assert holder.acquire()
    assert QueueLock.held_by_other(str(path))
    import spacr.queue_lock as queue_lock

    def refuse(fd):
        raise OSError("already closed")

    held = holder._fd
    monkeypatch.setattr(queue_lock.os, "close", refuse)
    holder.release()
    monkeypatch.undo()
    assert holder._fd is None
    import os

    os.close(held)
    assert not QueueLock.held_by_other(str(path))
    path.write_text("")
    assert QueueLock(str(path)).owner_pid() == "?"
    QueueLock(str(path)).release()
