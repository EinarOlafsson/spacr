"""Figures of a job for the page: found under the job folder, served by opaque id only."""
from __future__ import annotations

import hashlib
import os
import threading
from datetime import timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .session import parse_iso

__all__ = ["FigureRegistry", "list_for", "MAX_FILES", "MAX_BYTES", "TYPES"]

MAX_FILES = 200
MAX_BYTES = 20 * 1024 * 1024
TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".svg": "image/svg+xml", ".pdf": "application/pdf"}


def _within(path: str, root: str) -> bool:
    """True when the already-resolved ``path`` is ``root`` or under it."""
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


class FigureRegistry:
    """The ids handed out per job: ``id -> (real path, real root)``.

    The page can only name an id it was given; it never names a path.
    """

    def __init__(self) -> None:
        """Make an empty registry."""
        self._lock = threading.Lock()
        self._items: Dict[Tuple[str, str], Tuple[str, str]] = {}

    def add(self, job_id: str, path: str, root: str) -> str:
        """Register a file and return its opaque id.

        :param job_id: the job.
        :param path: the real path of the file.
        :param root: the real root it was found under.
        """
        fid = hashlib.sha256(path.encode("utf-8", "surrogateescape")).hexdigest()[:16]
        with self._lock:
            self._items[(job_id, fid)] = (path, root)
        return fid

    def resolve(self, job_id: str, fid: str) -> Optional[Tuple[str, str]]:
        """The path and content type for an id, re-checked now.

        :param job_id: the job the figure belongs to.
        :param fid: the opaque figure id handed to the client.
        :returns: None when the id is unknown or the file is no longer a plain
            file inside its root (moved, replaced by a symlink, too big).
        """
        with self._lock:
            entry = self._items.get((job_id, fid))
        if entry is None:
            return None
        path, root = entry
        try:
            if os.path.islink(path) or os.path.realpath(path) != path:
                return None
            if not _within(path, root) or not os.path.isfile(path):
                return None
            if os.path.getsize(path) > MAX_BYTES:
                return None
        except OSError:
            return None
        ctype = TYPES.get(os.path.splitext(path)[1].lower())
        return (path, ctype) if ctype else None


def list_for(info: Mapping[str, Any], registry: FigureRegistry) -> List[Dict[str, Any]]:
    """Figures a job wrote: pictures and PDFs under its folder, newest first.

    :param info: ``job_info`` from the controller (``id``, ``source``, ``started``).
    :param registry: where the ids are remembered.
    :returns: up to :data:`MAX_FILES` entries ``{id, name, kind, size, mtime}``.
    """
    source = str(info.get("source") or "")
    if not source or not os.path.isdir(source):
        return []
    root = os.path.realpath(source)
    started = parse_iso(info.get("started"))
    floor = started.astimezone(timezone.utc).timestamp() if started else 0.0
    found: List[Tuple[float, str, int]] = []
    for here, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            suffix = os.path.splitext(name)[1].lower()
            if suffix not in TYPES:
                continue
            full = os.path.join(here, name)
            try:
                if os.path.islink(full):
                    continue
                stat = os.stat(full)
            except OSError:
                continue
            if stat.st_mtime < floor or stat.st_size > MAX_BYTES:
                continue
            real = os.path.realpath(full)
            if not _within(real, root):
                continue
            found.append((stat.st_mtime, real, stat.st_size))
    found.sort(reverse=True)
    out = []
    for mtime, real, size in found[:MAX_FILES]:
        out.append({"id": registry.add(str(info.get("id", "")), real, root),
                    "name": os.path.relpath(real, root), "kind": TYPES[os.path.splitext(real)[1].lower()],
                    "size": size, "mtime": mtime})
    return out
