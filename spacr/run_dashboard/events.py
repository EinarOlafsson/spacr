"""A thread-safe ring of dashboard events with sequence numbers (for SSE resume)."""
from __future__ import annotations

import asyncio
import collections
import threading
from typing import Any, Deque, Dict, List, Tuple

__all__ = ["EventHub"]


class EventHub:
    """Publish from any thread; wait for news on an asyncio loop.

    :param size: how many events are kept for a reconnecting browser.
    """

    def __init__(self, size: int = 5000):
        """Make an empty hub."""
        self._lock = threading.Lock()
        self._events: Deque[Tuple[int, str, Any]] = collections.deque(maxlen=size)
        self._seq = 0
        self._waiters: List[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    @property
    def seq(self) -> int:
        """The newest sequence number."""
        with self._lock:
            return self._seq

    def post(self, kind: str, data: Any) -> int:
        """Add an event and wake every waiting reader.

        :param kind: the event name (``jobs``, ``job``, ``console``, ...).
        :param data: JSON-serialisable payload.
        :returns: its sequence number.
        """
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._events.append((seq, kind, data))
            waiters = list(self._waiters)
        for loop, flag in waiters:
            try:
                loop.call_soon_threadsafe(flag.set)
            except RuntimeError:  # loop closed
                pass
        return seq

    def since(self, seq: int) -> List[Dict[str, Any]]:
        """Every kept event newer than ``seq``, oldest first.

        :param seq: the last sequence number the client has.
        """
        with self._lock:
            return [{"seq": s, "kind": k, "data": d} for s, k, d in self._events if s > seq]

    def oldest(self) -> int:
        """The oldest kept sequence number (0 when empty)."""
        with self._lock:
            return self._events[0][0] if self._events else 0

    async def wait(self, seq: int, timeout: float) -> List[Dict[str, Any]]:
        """Events after ``seq``, waiting up to ``timeout`` seconds for one.

        :param seq: the last sequence the reader has.
        :param timeout: seconds to wait.
        """
        loop = asyncio.get_running_loop()
        flag = asyncio.Event()
        entry = (loop, flag)
        with self._lock:
            self._waiters.append(entry)
        try:
            news = self.since(seq)
            if news:
                return news
            try:
                await asyncio.wait_for(flag.wait(), timeout)
            except asyncio.TimeoutError:
                return []
            return self.since(seq)
        finally:
            with self._lock:
                if entry in self._waiters:
                    self._waiters.remove(entry)
