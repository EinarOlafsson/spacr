"""Run dashboard settings: off by default, read from the spaCR preferences store."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Mapping, Optional

__all__ = ["DashboardSettings", "load_settings", "state_root", "KEY_ENABLED",
           "KEY_REMOTE", "KEY_PORT", "KEY_TUNNEL", "KEY_ROOTS", "PORT_RANGE"]

KEY_ENABLED = "dashboard/enabled"
KEY_REMOTE = "dashboard/remote"
KEY_PORT = "dashboard/port"
KEY_TUNNEL = "dashboard/tunnel"
KEY_ROOTS = "dashboard/allowed_roots"
#: the ports tried when ``dashboard/port`` is 0
PORT_RANGE = range(8765, 8796)
TUNNELS = ("auto", "tailscale", "cloudflared")


@dataclass
class DashboardSettings:
    """What the user chose for the run dashboard.

    :param enabled: serve the dashboard while a run goes on (default off).
    :param remote: reach it from outside this network through a secure tunnel.
    :param port: 0 picks the first free port of :data:`PORT_RANGE`.
    :param tunnel: ``auto``, ``tailscale`` or ``cloudflared``.
    :param allowed_roots: extra folders the page may add jobs from.
    """

    enabled: bool = False
    remote: bool = False
    port: int = 0
    tunnel: str = "auto"
    allowed_roots: List[str] = field(default_factory=list)


def state_root() -> Path:
    """The folder dashboard sessions live in (``SPACR_DASHBOARD_HOME`` wins)."""
    configured = os.environ.get("SPACR_DASHBOARD_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    from ..logging_util import _spacr_home

    return _spacr_home() / "dashboard"


def _as_bool(raw: Any, default: bool) -> bool:
    """Read a stored value as a bool."""
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _store() -> Any:
    """The preferences store, or None when Qt is not available."""
    try:
        from ..qt.preferences import _settings  # the store Preferences writes

        return _settings()
    except Exception:  # noqa: BLE001 - no Qt means defaults
        return None


def load_settings(values: Optional[Mapping[str, Any]] = None) -> DashboardSettings:
    """Read the dashboard settings.

    :param values: a ``{key: value}`` mapping used instead of the preferences
        store (tests, the command line).
    :returns: the settings; every unreadable value falls back to its default.
    """
    store = None
    if values is None:
        store = _store()

    def get(key: str, default: Any) -> Any:
        """One stored value."""
        if values is not None:
            return values.get(key, default)
        if store is None:
            return default
        try:
            return store.value(key, default)
        except Exception:  # noqa: BLE001
            return default

    try:
        port = int(get(KEY_PORT, 0))
    except (TypeError, ValueError):
        port = 0
    if not 0 <= port <= 65535:
        port = 0
    tunnel = str(get(KEY_TUNNEL, "auto") or "auto")
    roots = get(KEY_ROOTS, [])
    if isinstance(roots, str):
        roots = [r for r in roots.split(os.pathsep) if r.strip()]
    return DashboardSettings(
        enabled=_as_bool(get(KEY_ENABLED, False), False),
        remote=_as_bool(get(KEY_REMOTE, False), False),
        port=port, tunnel=tunnel if tunnel in TUNNELS else "auto",
        allowed_roots=[str(r) for r in (roots or [])])
