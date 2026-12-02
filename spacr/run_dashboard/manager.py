"""The dashboard life cycle: start with the first job, expire 24 h after the last.

One :class:`DashboardManager` belongs to one Job queue controller. It makes a
session (credentials, certificate, tunnel) when the first job of a run starts,
tells the person where to look (console, optional notification), and removes
everything once the run has been over for 24 hours.
"""
from __future__ import annotations

import atexit
import socket
import ssl
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QTimer, Signal

from . import auth, netif, server, session as sessions, tls, tunnel
from .config import PORT_RANGE, DashboardSettings, state_root
from .events import EventHub
from .qt_bridge import QueueBridge

__all__ = ["DashboardManager"]


def _default_notify(message: Dict[str, Any]) -> None:
    """Send ``message`` through the notification channels the person set up."""
    from .. import run_journal

    config = run_journal._notification_config()
    if config:
        run_journal._dispatch_notification(message, config)


class DashboardManager(QObject):
    """Serve the dashboard for the runs of ``controller``.

    :param controller: the Job queue controller.
    :param settings: the dashboard settings.
    :param root: the state root; ``~/.spacr/dashboard`` by default.
    :param tunnel_factory: ``kind -> TunnelManager`` (tests inject mocks).
    :param notify: ``message dict -> None``; the run-journal channels by default.
    :param echo: ``text -> None`` for a headless run (stderr); None in the GUI.
    :param lan: ``() -> [addresses]``.
    :param verify: ``(url, nonce) -> bool``, the public-URL check.
    :param port_range: ports tried when the setting is 0; None lets the system choose.
    """

    _say_requested = Signal(str, bool)
    _tunnel_finished = Signal(object)

    def __init__(self, controller: Any, settings: DashboardSettings, *,
                 root: Optional[Path] = None,
                 tunnel_factory: Optional[Callable[[str], tunnel.TunnelManager]] = None,
                 notify: Optional[Callable[[Dict[str, Any]], None]] = None,
                 echo: Optional[Callable[[str], None]] = None,
                 lan: Callable[[], List[str]] = netif.lan_addresses,
                 verify: Callable[[str, str], bool] = tunnel.verify_public_url,
                 port_range: Optional[range] = PORT_RANGE, expiry_ms: int = 600_000):
        """Purge old sessions and wait for the first job."""
        super().__init__(controller)
        self.controller = controller
        self.settings = settings
        self.root = Path(root) if root else state_root()
        self._tunnel_factory = tunnel_factory or (lambda kind: tunnel.TunnelManager(kind))
        self._notify = notify or _default_notify
        self._echo = echo
        self._lan = lan
        self._verify = verify
        self._range = port_range
        self.session: Optional[sessions.DashboardSession] = None
        self.ctx: Optional[server.DashboardContext] = None
        self.server: Optional[server.DashboardServer] = None
        self.bridge: Optional[QueueBridge] = None
        self.tunnel: Optional[tunnel.TunnelManager] = None
        self.hub: Optional[EventHub] = None
        self.password = ""
        self.urls: List[str] = []
        self._say_requested.connect(self._say)
        self._tunnel_finished.connect(self._on_tunnel)
        self._timer = QTimer(self)
        self._timer.setInterval(expiry_ms)
        self._timer.timeout.connect(self._check_expiry)
        self._timer.start()
        sessions.purge_expired(self.root)
        controller.running_changed.connect(self._on_running)
        atexit.register(self.stop)

    # ----------------------------------------------------------- output ---

    def _say(self, text: str, problem: bool = False) -> None:
        """One console line (and one stderr line when headless)."""
        self.controller._say("{text}", problem=problem, text=text)
        if self._echo is not None:
            self._echo(text)

    # ------------------------------------------------------------ start ---

    def _on_running(self, job_id: str) -> None:
        """A job started or the queue went idle."""
        if job_id:
            if self.session is not None:
                self.session.mark_run_started()
                self.session.save()
            if self.server is None:
                self.start()
            return
        if (self.session is not None and not self.controller.waiting()
                and not self.controller.paused):
            self.session.mark_run_ended()
            self.session.save()
            self._say(f"The run dashboard stays up until {self.session.expires} (UTC); "
                      "then its page, password and certificate are deleted.")

    def start(self) -> bool:
        """Make a session and start serving.

        :returns: False when the server could not start (the console says why).
        """
        machine = socket.gethostname()
        sess = sessions.new_session(self.root)
        password = auth.new_password()
        sess.password_hash = auth.hash_password(password)
        remote = bool(self.settings.remote)
        sess.mode = "remote" if remote else "local"
        hub = EventHub()
        bridge = QueueBridge(self.controller, hub, self.settings.allowed_roots)
        ssl_ctx: Optional[ssl.SSLContext] = None
        bind = ["127.0.0.1"]
        lan: List[str] = []
        fingerprint = ""
        if not remote:
            lan = [a for a in self._lan() if not netif.is_public(a)]
            names = [machine, f"{machine}.local"]
            made = tls.ensure_self_signed(sess.directory, names + lan + ["127.0.0.1"])
            if made is None:
                self._say("The run dashboard cannot make a certificate here (neither the "
                          "cryptography package nor openssl was found), so it is only "
                          "reachable on this computer.", True)
            else:
                cert, key, fingerprint = made
                ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ssl_ctx.load_cert_chain(cert, key)
                bind = bind + lan
        ctx = server.DashboardContext(
            bridge=bridge, hub=hub, session=sess, scheme="https" if ssl_ctx else "http",
            mode=sess.mode, store=auth.SessionStore(), limiter=auth.RateLimiter(),
            say=lambda text, problem: self._say_requested.emit(text, bool(problem)),
            version=str(self.controller.snapshot().get("version", "")))
        for host in [machine.lower(), f"{machine.lower()}.local"] + lan:
            ctx.allow_host(host)
        srv = server.DashboardServer(ctx, bind, ssl_ctx, port=self.settings.port,
                                     port_range=self._range)
        try:
            port = srv.start()
        except (RuntimeError, ValueError, OSError) as exc:
            bridge.close()
            sess.delete()
            self._say(f"The run dashboard could not start: {exc}", True)
            return False
        self.session, self.ctx, self.server, self.bridge, self.hub = sess, ctx, srv, bridge, hub
        self.password = password
        sess.bind, sess.port, sess.cert_sha256 = list(bind), port, fingerprint
        sess.save()
        scheme = ctx.scheme
        self.urls = ([f"{scheme}://{a}:{port}" for a in ["127.0.0.1"] + lan]
                     + ([f"{scheme}://{machine}.local:{port}"] if not remote else []))
        bridge.publish_now()
        self._announce(fingerprint)
        if remote:
            self._start_tunnel(port)
        else:
            self._send_notification(self.urls[1] if len(self.urls) > 1 else self.urls[0])
        return True

    def _announce(self, fingerprint: str) -> None:
        """Say where the page is, once, with the password."""
        sess = self.session
        lines = [f"Run dashboard (alpha) on {sess.machine}: " + "  ".join(self.urls),
                 f"Name: {sess.username}   Password: {self.password}   (shown once; "
                 "only its hash is kept)"]
        if fingerprint:
            lines.append(f"Certificate SHA-256 (check it on the phone): {fingerprint}")
            lines.append("The certificate is self-signed, so the browser warns once; the page "
                         "still works, but installing it as an app and offline use need a "
                         "trusted address (localhost or outside access).")
        for line in lines:
            self._say(line)

    def _send_notification(self, url: str) -> None:
        """Tell the notification channels where the page is; never the password."""
        sess = self.session
        try:
            self._notify({"title": f"spaCR run dashboard ready on {sess.machine}",
                          "body": f"{url} (name {sess.username})", "failed": False})
        except Exception as exc:  # noqa: BLE001 - a broken channel must not stop the run
            self._say(f"The dashboard notification was not sent: {type(exc).__name__}", True)

    # ----------------------------------------------------------- tunnel ---

    def _start_tunnel(self, port: int) -> None:
        """Open the tunnel on a thread; the answer comes back on the GUI thread."""
        mgr = self._tunnel_factory(self.settings.tunnel)
        self.tunnel = mgr
        nonce = self.session.nonce

        def work() -> None:
            """Start, then check the public address end to end."""
            try:
                url = mgr.start(port)
                if not self._verify(url, nonce):
                    mgr.stop()
                    raise tunnel.TunnelError("The public address did not answer over "
                                             "verified HTTPS, so it was closed.")
                self._tunnel_finished.emit({"url": url})
            except tunnel.TunnelError as exc:
                self._tunnel_finished.emit({"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                mgr.stop()
                self._tunnel_finished.emit({"error": f"The tunnel failed: {type(exc).__name__}"})

        threading.Thread(target=work, name="spacr-dashboard-tunnel", daemon=True).start()

    def _on_tunnel(self, result: Any) -> None:
        """The tunnel is up (or is not). GUI thread."""
        if self.session is None or self.ctx is None:
            return
        if "error" in result:
            self._say(result["error"], True)
            return
        url = result["url"]
        parts = urlsplit(url)
        self.ctx.allow_host(parts.hostname or "")
        self.ctx.extra_origins.add(server._origin_of(url))
        self.session.public_url = url
        self.session.tunnel = self.tunnel.info if self.tunnel else None
        self.session.save()
        self.urls.append(url)
        until = self.session.expires or "24 h after the run ends"
        self._say(f"PUBLIC: this run can be controlled from the internet at {url} until "
                  f"{until}. Name: {self.session.username}  Password: {self.password}", True)
        self._send_notification(url)

    # ---------------------------------------------------------- the end ---

    def _check_expiry(self) -> None:
        """Every ten minutes: has the run been over for 24 hours?"""
        if self.session is not None and (self.session.is_expired()
                                         or not self.session.directory.exists()):
            self.shutdown_session()

    def stop(self) -> None:
        """Stop serving and close the tunnel (tunnel first). The folder stays."""
        if self.tunnel is not None:
            try:
                self.tunnel.stop()
            except Exception:  # noqa: BLE001
                pass
            self.tunnel = None
        if self.bridge is not None:
            self.bridge.close()
        if self.server is not None:
            self.server.stop()
            self.server = None

    def shutdown_session(self) -> None:
        """End the session: tunnel, server, then every file of it."""
        sess = self.session
        self.stop()
        if sess is not None:
            sess.delete()
        self.session = None
        self.ctx = None
        self.password = ""
        self.urls = []
        self._say("The run dashboard has expired and was deleted.")

    def revoke(self) -> Optional[str]:
        """Sign every device out and set a new password.

        :returns: the new password, None when no dashboard is up.
        """
        if self.ctx is None:
            return None
        self.password = self.ctx.revoke()
        self._say(f"Run dashboard password changed. Name: {self.session.username}   "
                  f"Password: {self.password}", True)
        return self.password

    def status(self) -> Dict[str, Any]:
        """What is running, for ``spacr run dashboard --status``."""
        sess = self.session
        return {"running": self.server is not None, "urls": list(self.urls),
                "username": sess.username if sess else "", "expires": sess.expires if sess else "",
                "mode": sess.mode if sess else ""}
