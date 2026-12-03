"""Credentials, sessions, CSRF and rate limits for the run dashboard (stdlib only)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = ["new_password", "hash_password", "verify_password", "SessionStore",
           "RateLimiter", "new_csrf_token", "csrf_matches", "IDLE_SECONDS",
           "ABSOLUTE_SECONDS", "SCRYPT_N"]

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1
IDLE_SECONDS = 12 * 3600
ABSOLUTE_SECONDS = 24 * 3600
_DUMMY_HASH = ""


def new_password() -> str:
    """A fresh password: 144 bits, url-safe, 24 characters."""
    return secrets.token_urlsafe(18)


def _b64(raw: bytes) -> str:
    """Bytes as text."""
    return base64.b64encode(raw).decode("ascii")


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """The scrypt record ``scrypt$n$r$p$salt$hash`` of ``password``.

    :param password: the plain password.
    :param salt: 16 random bytes by default.
    """
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N,
                            r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """True when ``password`` matches the stored record (constant-time compare).

    A malformed record never matches, and scrypt still runs, so the time does
    not tell a wrong name from a wrong password.

    :param password: what was typed.
    :param stored: the record from :func:`hash_password`.
    """
    global _DUMMY_HASH
    try:
        kind, n, r, p, salt, want = stored.split("$")
        if kind != "scrypt":
            raise ValueError(kind)
        got = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt),
                             n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(_b64(got), want)
    except (ValueError, TypeError):
        if not _DUMMY_HASH:
            _DUMMY_HASH = hash_password("x")
        hashlib.scrypt(password.encode("utf-8"), salt=b"0" * 16, n=SCRYPT_N,
                       r=SCRYPT_R, p=SCRYPT_P, dklen=32)
        return False


def new_csrf_token() -> str:
    """A new per-session CSRF token."""
    return secrets.token_urlsafe(24)


def csrf_matches(expected: str, given: Optional[str]) -> bool:
    """Constant-time comparison of the CSRF token.

    :param expected: the session token.
    :param given: the ``X-CSRF-Token`` header.
    """
    if not expected or not given:
        return False
    return hmac.compare_digest(str(expected), str(given))


class SessionStore:
    """Logged-in browsers, in memory only; the id is stored as its sha256.

    :param clock: seconds since the epoch (tests pass a fake).
    :param idle: idle time after which a session ends.
    :param absolute: life time of a session, at most.
    """

    def __init__(self, clock: Callable[[], float] = time.time,
                 idle: float = IDLE_SECONDS, absolute: float = ABSOLUTE_SECONDS):
        """Make an empty store."""
        self._clock = clock
        self._idle = idle
        self._absolute = absolute
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._nonces: Dict[str, float] = {}

    @staticmethod
    def _key(sid: str) -> str:
        """The stored form of a session id."""
        return hashlib.sha256(str(sid).encode("utf-8")).hexdigest()

    def create(self, ip: str, deadline: Optional[float] = None) -> Tuple[str, str]:
        """Start a session with a new id (so no id survives a login).

        :param ip: the client address, for the log.
        :param deadline: epoch seconds the session may not outlive.
        :returns: ``(session id, csrf token)``.
        """
        sid = secrets.token_urlsafe(32)
        now = self._clock()
        end = now + self._absolute
        if deadline is not None:
            end = min(end, deadline)
        with self._lock:
            self._sessions[self._key(sid)] = {
                "created": now, "last": now, "end": end, "ip": ip,
                "csrf": new_csrf_token()}
            return sid, self._sessions[self._key(sid)]["csrf"]

    def get(self, sid: Optional[str]) -> Optional[Dict[str, Any]]:
        """The live session of ``sid``, or None (unknown, idle too long, expired).

        :param sid: the session id from the cookie, or None.
        """
        if not sid:
            return None
        key = self._key(sid)
        now = self._clock()
        with self._lock:
            entry = self._sessions.get(key)
            if entry is None:
                return None
            if now - entry["last"] > self._idle or now >= entry["end"]:
                del self._sessions[key]
                return None
            entry["last"] = now
            return dict(entry)

    def drop(self, sid: Optional[str]) -> None:
        """End one session.

        :param sid: the session id; None does nothing.
        """
        if sid:
            with self._lock:
                self._sessions.pop(self._key(sid), None)

    def drop_all(self) -> int:
        """End every session ("sign out every device").

        :returns: how many were live.
        """
        with self._lock:
            count = len(self._sessions)
            self._sessions.clear()
            return count

    def count(self) -> int:
        """How many sessions are stored."""
        with self._lock:
            return len(self._sessions)

    def new_login_nonce(self) -> str:
        """A short-lived value the login page keeps in a cookie (login CSRF)."""
        nonce = secrets.token_urlsafe(16)
        now = self._clock()
        with self._lock:
            self._nonces = {k: v for k, v in self._nonces.items() if v > now}
            self._nonces[nonce] = now + 600
        return nonce

    def login_nonce_ok(self, nonce: Optional[str]) -> bool:
        """True for a login nonce this store handed out and that is still fresh.

        :param nonce: the nonce the login form sent back.
        """
        if not nonce:
            return False
        now = self._clock()
        with self._lock:
            good = False
            for known, until in self._nonces.items():
                if hmac.compare_digest(known, str(nonce)) and until > now:
                    good = True
            return good


class RateLimiter:
    """Login lockout and an API token bucket.

    :param clock: seconds (tests pass a fake).
    :param per_ip: failures per ``window`` before an address is locked out.
    :param window: seconds failures are counted over, and the lockout lasts.
    :param global_limit: failures after which login is switched off until revoked.
    """

    def __init__(self, clock: Callable[[], float] = time.time, per_ip: int = 5,
                 window: float = 900.0, global_limit: int = 50,
                 api_rate: float = 30.0):
        """Make a limiter with nothing recorded."""
        self._clock = clock
        self._per_ip = per_ip
        self._window = window
        self._global_limit = global_limit
        self._rate = api_rate
        self._lock = threading.Lock()
        self._failures: Dict[str, list] = {}
        self._locked_until: Dict[str, float] = {}
        self._global = 0
        self._buckets: Dict[str, Tuple[float, float]] = {}

    @property
    def global_locked(self) -> bool:
        """True once too many logins failed overall."""
        return self._global >= self._global_limit

    def retry_after(self, ip: str) -> int:
        """Seconds until ``ip`` may try again; 0 when it may now.

        :param ip: the client address.
        """
        with self._lock:
            until = self._locked_until.get(ip, 0.0)
        return max(0, int(until - self._clock() + 0.999)) if until > self._clock() else 0

    def record_failure(self, ip: str) -> None:
        """Count a failed login; the fifth in a window locks the address.

        :param ip: the client address.
        """
        now = self._clock()
        with self._lock:
            self._global += 1
            recent = [t for t in self._failures.get(ip, []) if now - t < self._window]
            recent.append(now)
            self._failures[ip] = recent
            if len(recent) >= self._per_ip:
                self._locked_until[ip] = now + self._window
                self._failures[ip] = []

    def record_success(self, ip: str) -> None:
        """A good login clears the address (not the global count).

        :param ip: the client address.
        """
        with self._lock:
            self._failures.pop(ip, None)

    def reset(self) -> None:
        """Forget everything (a revoke)."""
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()
            self._global = 0

    def allow_api(self, key: str) -> bool:
        """Token bucket: ``api_rate`` requests per second per session.

        :param key: the session the request belongs to.
        """
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self._rate, now))
            tokens = min(self._rate, tokens + (now - last) * self._rate)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True
