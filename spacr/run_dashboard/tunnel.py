"""A secure tunnel for outside access: Tailscale Funnel or a cloudflared quick tunnel.

Neither program ships with spaCR. Both are found with ``which`` and started
through injectable ``run``/``popen`` callables so tests never start a real
tunnel. The server itself stays on 127.0.0.1; the tunnel is what puts HTTPS
on the internet.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from typing import Any, Callable, Dict, Optional

__all__ = ["TunnelManager", "TunnelError", "INSTALL_MESSAGE", "verify_public_url"]

INSTALL_MESSAGE = (
    "Outside access is on but no secure tunnel is installed. Install Tailscale "
    "(https://tailscale.com/download, then `tailscale up` and enable Funnel) or "
    "cloudflared (https://developers.cloudflare.com/cloudflare-one/connections/"
    "connect-networks/downloads/). The page is only on this computer for now.")
_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


class TunnelError(Exception):
    """The tunnel could not be made; the message says what to do."""


def _killpg(pid: int) -> None:
    """End a tunnel process group, only if it is still a cloudflared."""
    try:
        if b"cloudflared" not in open(f"/proc/{pid}/cmdline", "rb").read():
            return
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass


def verify_public_url(url: str, nonce: str, fetch: Optional[Callable[[str], bytes]] = None,
                      timeout: float = 30.0, sleep: Callable[[float], None] = time.sleep) -> bool:
    """True when ``<url>/healthz`` answers with ``nonce`` over verified HTTPS.

    :param url: the public URL; must start with ``https://``.
    :param nonce: the session nonce.
    :param fetch: ``url -> body bytes`` (tests); a certificate-verifying GET by default.
    :param timeout: how long to keep trying while the name spreads.
    :param sleep: injectable pause.
    """
    if not url.startswith("https://"):
        return False

    def default_fetch(target: str) -> bytes:
        """GET with the default (verifying) TLS context."""
        with urllib.request.urlopen(target, timeout=10) as resp:  # noqa: S310 - https only
            return resp.read(4096)

    getter = fetch or default_fetch
    deadline = time.monotonic() + timeout
    while True:
        try:
            if json.loads(getter(url.rstrip("/") + "/healthz")).get("nonce") == nonce:
                return True
        except Exception:  # noqa: BLE001 - not reachable yet
            pass
        if time.monotonic() >= deadline:
            return False
        sleep(2.0)


class TunnelManager:
    """Start and stop the tunnel to ``http://127.0.0.1:port``.

    :param kind: ``auto`` (Tailscale first, then cloudflared), ``tailscale`` or ``cloudflared``.
    :param which: program finder.
    :param popen: process starter (cloudflared).
    :param run: command runner (tailscale).
    :param kill: ``pid -> None`` stopping a cloudflared group.
    :param timeout: seconds to wait for the cloudflared URL.
    """

    def __init__(self, kind: str = "auto", which: Callable[[str], Optional[str]] = shutil.which,
                 popen: Callable[..., Any] = subprocess.Popen,
                 run: Callable[..., Any] = subprocess.run,
                 kill: Callable[[int], None] = _killpg, timeout: float = 30.0):
        """Remember how to start things; nothing starts yet."""
        self.kind = kind
        self._which = which
        self._popen = popen
        self._run = run
        self._kill = kill
        self._timeout = timeout
        self.active = ""
        self.url = ""
        self._proc: Any = None
        self._tailscale = ""

    def detect(self) -> Optional[str]:
        """The tunnel program that can be used, or None."""
        order = ["tailscale", "cloudflared"] if self.kind == "auto" else [self.kind]
        for name in order:
            if self._which(name):
                return name
        return None

    @property
    def info(self) -> Optional[Dict[str, Any]]:
        """``{"kind", "pid"}`` for the session record, None when no tunnel runs."""
        if not self.active:
            return None
        return {"kind": self.active, "pid": getattr(self._proc, "pid", 0) or 0}

    def start(self, port: int) -> str:
        """Open the tunnel.

        :param port: the loopback port of the dashboard.
        :returns: the public ``https://`` URL.
        :raises TunnelError: with the install message when nothing is installed,
            or the reason when the program failed.
        """
        name = self.detect()
        if name is None:
            raise TunnelError(INSTALL_MESSAGE)
        if name == "tailscale":
            try:
                self.url = self._start_tailscale(port)
                self.active = "tailscale"
                return self.url
            except TunnelError:
                if self.kind != "auto" or not self._which("cloudflared"):
                    raise
        self.url = self._start_cloudflared(port)
        self.active = "cloudflared"
        return self.url

    def _start_tailscale(self, port: int) -> str:
        """Tailscale Funnel to the loopback port."""
        exe = self._which("tailscale")
        out = self._run([exe, "status", "--json"], capture_output=True, text=True, timeout=20)
        try:
            data = json.loads(out.stdout or "{}")
        except ValueError:
            data = {}
        if data.get("BackendState") != "Running":
            raise TunnelError("Tailscale is installed but not running. Run `tailscale up`.")
        dns = str((data.get("Self") or {}).get("DNSName", "")).rstrip(".")
        if not dns:
            raise TunnelError("Tailscale gave no machine name; is Funnel enabled for it?")
        done = self._run([exe, "funnel", "--bg", "--https=443", "--set-path=/",
                          f"http://127.0.0.1:{port}"], capture_output=True, text=True, timeout=30)
        if getattr(done, "returncode", 1) != 0:
            raise TunnelError("Tailscale Funnel did not start: enable Funnel for this machine "
                              "in the Tailscale admin console.")
        self._tailscale = exe
        return f"https://{dns}"

    def _start_cloudflared(self, port: int) -> str:
        """A cloudflared quick tunnel; the URL is read from its log."""
        exe = self._which("cloudflared")
        proc = self._popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                           start_new_session=True)
        self._proc = proc
        found: "queue.Queue[str]" = queue.Queue()

        def read() -> None:
            """Look for the quick-tunnel URL in the program output."""
            for line in proc.stderr or []:
                match = _URL_RE.search(line)
                if match:
                    found.put(match.group(0))
                    return

        threading.Thread(target=read, daemon=True).start()
        try:
            return found.get(timeout=self._timeout)
        except queue.Empty:
            self.stop()
            raise TunnelError("cloudflared did not give a public address in time.") from None

    def stop(self) -> None:
        """Close the tunnel (idempotent)."""
        if self.active == "tailscale" or self._tailscale:
            try:
                self._run([self._tailscale, "funnel", "--https=443", "off"],
                          capture_output=True, text=True, timeout=20)
            except Exception:  # noqa: BLE001 - best effort
                pass
        if self._proc is not None:
            try:
                self._kill(int(getattr(self._proc, "pid", 0) or 0))
            except Exception:  # noqa: BLE001
                pass
        self._proc = None
        self._tailscale = ""
        self.active = ""
        self.url = ""
