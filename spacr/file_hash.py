"""The hex digest of a file's bytes (or a folder's files), the one implementation every module calls.

A file is read in blocks, so a checkpoint of several gigabytes never sits in
memory whole. The block size changes only speed, never the digest.
"""
import hashlib
import os
from typing import Any

__all__ = ["file_hash"]


def file_hash(path: Any, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    """Return the lowercase hex digest of the bytes of ``path``.

    A file is digested as its bytes. A folder (a ``.zarr`` model) is digested
    as each file's path relative to it, a zero byte, then that file's bytes,
    in sorted path order, so the same stored folder always gives the same
    digest wherever it sits.

    :param path: the file or folder, as a string or path-like object.
    :param algo: a :mod:`hashlib` algorithm name, such as ``"sha256"`` or ``"md5"``.
    :param chunk: bytes read at a time.
    :returns: the hex digest; for a file, the same string ``hashlib`` gives for its whole bytes.
    :raises OSError: when a file cannot be opened or read.
    :raises ValueError: when ``algo`` is not a hashlib algorithm.
    """
    digest = hashlib.new(algo)
    root = os.fspath(path)

    def take(name: str) -> None:
        """Feed one file's bytes to the digest."""
        with open(name, "rb") as handle:
            for block in iter(lambda: handle.read(chunk), b""):
                digest.update(block)

    if not os.path.isdir(root):
        take(root)
        return digest.hexdigest()
    names = sorted(
        os.path.relpath(os.path.join(folder, name), root)
        for folder, _dirs, files in os.walk(root) for name in files)
    for relative in names:
        digest.update(relative.replace(os.sep, "/").encode() + b"\0")
        take(os.path.join(root, relative))
    return digest.hexdigest()
