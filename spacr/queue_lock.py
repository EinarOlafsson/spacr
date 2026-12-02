"""A lock file the one process that runs Job queue jobs holds.

``spacr run`` refuses to change the queue file while another spaCR (the GUI or
a headless ``spacr run start``) holds this lock: one writer at a time.
"""
from __future__ import annotations

import os
from typing import Optional

__all__ = ["QueueLock"]


class QueueLock:
    """An exclusive advisory lock on ``path`` that stores the owner process id.

    :param path: the lock file.
    """

    def __init__(self, path: str):
        """Remember the lock file; nothing is taken yet."""
        self.path = str(path)
        self._fd: Optional[int] = None

    def _lock(self, fd: int) -> bool:
        """Try to take the OS lock on ``fd`` without waiting."""
        try:
            if os.name == "nt":  # pragma: no cover - Windows
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def acquire(self) -> bool:
        """Take the lock.

        :returns: False when another process (or lock object) holds it.
        """
        if self._fd is not None:
            return True
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        if not self._lock(fd):
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self._fd = fd
        return True

    def owner_pid(self) -> str:
        """The process id written in the lock file, ``"?"`` when unreadable."""
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                return handle.read().strip() or "?"
        except OSError:
            return "?"

    def release(self) -> None:
        """Let go of the lock."""
        if self._fd is None:
            return
        try:
            os.close(self._fd)  # closing drops the flock
        except OSError:
            pass
        self._fd = None

    @staticmethod
    def held_by_other(path: str) -> bool:
        """True when some process holds the lock at ``path`` right now.

        :param path: the lock file.
        """
        if not os.path.exists(path):
            return False
        probe = QueueLock(path)
        if probe.acquire():
            probe.release()
            return False
        return True
