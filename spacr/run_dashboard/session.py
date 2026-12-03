"""A dashboard session: its folder, its record and its 24 h expiry."""
from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import string
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = ["DashboardSession", "new_session", "purge_expired", "EXPIRY_HOURS",
           "HARD_CAP_DAYS", "parse_iso", "now_iso"]

EXPIRY_HOURS = 24
HARD_CAP_DAYS = 7


def now_iso(now: Optional[datetime] = None) -> str:
    """UTC time as ISO text."""
    return (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()


def parse_iso(text: Any) -> Optional[datetime]:
    """Read an ISO time (naive means UTC); None when blank or unreadable.

    :param text: the time text.
    """
    if not text:
        return None
    try:
        value = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


@dataclass
class DashboardSession:
    """One run dashboard: who can log in, where it listens, when it dies.

    The password itself is never stored, only its scrypt hash.

    :param session_id: the random id of this dashboard.
    :param machine: the name of the machine it runs on.
    :param created: when it was made, as ISO time.
    """

    session_id: str
    machine: str
    created: str
    username: str = ""
    password_hash: str = ""
    mode: str = "local"
    bind: List[str] = field(default_factory=list)
    port: int = 0
    public_url: str = ""
    cert_sha256: str = ""
    run_ended: str = ""
    expires: str = ""
    nonce: str = ""
    tunnel: Optional[Dict[str, Any]] = None
    root: str = field(default="", repr=False)

    # ---------------------------------------------------------- paths ---

    @property
    def directory(self) -> Path:
        """The session folder."""
        return Path(self.root) / self.session_id

    # -------------------------------------------------------- expiry ---

    def mark_run_ended(self, now: Optional[datetime] = None) -> None:
        """The queue went idle: the 24 h clock starts (hard cap: 7 days)."""
        now = now or datetime.now(timezone.utc)
        self.run_ended = now_iso(now)
        cap = (parse_iso(self.created) or now) + timedelta(days=HARD_CAP_DAYS)
        self.expires = now_iso(min(now + timedelta(hours=EXPIRY_HOURS), cap))

    def mark_run_started(self) -> None:
        """A job started again: the clock stops."""
        self.run_ended = ""
        self.expires = ""

    def hard_deadline(self) -> datetime:
        """created + 7 days: no session lives longer, however many jobs it gets."""
        return (parse_iso(self.created) or datetime.now(timezone.utc)) + timedelta(days=HARD_CAP_DAYS)

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        """True when the 24 h after the run, or the hard cap, has passed."""
        now = now or datetime.now(timezone.utc)
        if now >= self.hard_deadline():
            return True
        deadline = parse_iso(self.expires)
        return bool(deadline is not None and now >= deadline)

    def login_deadline(self) -> datetime:
        """The latest a session cookie created now may live."""
        now = datetime.now(timezone.utc)
        deadline = parse_iso(self.expires) or self.hard_deadline()
        return min(deadline, now + timedelta(hours=EXPIRY_HOURS), self.hard_deadline())

    # ------------------------------------------------------ storage ---

    def save(self) -> None:
        """Write ``session.json`` (0600) inside the 0700 session folder."""
        folder = self.directory
        folder.mkdir(parents=True, exist_ok=True)
        os.chmod(folder, 0o700)
        data = asdict(self)
        data.pop("root", None)
        path = folder / "session.json"
        tmp = folder / "session.json.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, folder: Path) -> Optional["DashboardSession"]:
        """Read a session folder; None when it holds no readable record.

        :param folder: the session folder.
        """
        try:
            data = json.loads((Path(folder) / "session.json").read_text("utf-8"))
            known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            known["root"] = str(Path(folder).parent)
            return cls(**known)
        except (OSError, ValueError, TypeError):
            return None

    def delete(self) -> None:
        """Remove the whole session folder (credentials, certificate, logs)."""
        shutil.rmtree(self.directory, ignore_errors=True)


def new_session(root: Path, machine: Optional[str] = None, now: Optional[datetime] = None
                ) -> DashboardSession:
    """Make a session record with a fresh id and user name, and create its folder.

    :param root: the state root (0700 is set on it).
    :param machine: the machine name; this computer's by default.
    :param now: the clock (tests).
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    session = DashboardSession(
        session_id=secrets.token_hex(8), machine=machine or socket.gethostname(),
        created=now_iso(now),
        username="spacr-" + "".join(secrets.choice(string.ascii_lowercase) for _ in range(4)),
        nonce=secrets.token_hex(8), root=str(root))
    session.save()
    return session


def _kill_cloudflared(pid: Any) -> None:
    """Stop a recorded cloudflared, only if that pid still is one."""
    try:
        pid = int(pid)
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, TypeError, ValueError):
        return
    if b"cloudflared" in cmd:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def purge_expired(root: Path, now: Optional[datetime] = None) -> List[str]:
    """Remove every session folder that is past its expiry (crash-safe clean up).

    :param root: the state root.
    :param now: the clock (tests).
    :returns: the ids removed.
    """
    now = now or datetime.now(timezone.utc)
    removed: List[str] = []
    root = Path(root)
    if not root.is_dir():
        return removed
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        session = DashboardSession.load(folder)
        if session is None:
            age = now.timestamp() - folder.stat().st_mtime
            if age < 3600:
                continue
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
            continue
        if session.is_expired(now):
            if session.tunnel and session.tunnel.get("kind") == "cloudflared":
                _kill_cloudflared(session.tunnel.get("pid"))
            session.delete()
            removed.append(session.session_id)
    return removed
