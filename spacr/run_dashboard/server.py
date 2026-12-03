"""The dashboard web server: aiohttp on a thread of its own.

Middleware order (outermost first): access log, security headers, host check,
authentication, CSRF, rate limit. Every route either reads or calls the
whitelisted operations of :mod:`spacr.run_dashboard.service` through the
:class:`spacr.run_dashboard.qt_bridge.QueueBridge`.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hmac
import json
import os
import re
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set
from urllib.parse import urlsplit

from aiohttp import web


def _typed_key(kind: str, name: str, typ: Any) -> Any:
    """A typed aiohttp key where this aiohttp has them, else the plain name."""
    maker = getattr(web, kind, None)
    return maker(name, typ) if maker else name


_STREAMS = _typed_key("AppKey", "streams", set)
_SID = _typed_key("RequestKey", "sid", str)
_ENTRY = _typed_key("RequestKey", "session", dict)

from . import auth, figures, netif, service
from .config import PORT_RANGE
from .events import EventHub
from .session import DashboardSession

__all__ = ["DashboardContext", "DashboardServer", "build_app", "assert_never_http_public",
           "COOKIE", "LOGIN_COOKIE"]

COOKIE = "__Host-spacr_dash"
LOGIN_COOKIE = "__Host-spacr_login"
STATIC_DIR = Path(__file__).resolve().parent / "static"
_FID_RE = re.compile(r"^[0-9a-f]{16}$")
_MAX_LOG = 256 * 1024
_CSP = ("default-src 'self'; img-src 'self' data: blob:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
#: fixed name -> (file in static/, content type); there is no directory route
_STATIC = {
    "app.css": ("app.css", "text/css; charset=utf-8"),
    "app.js": ("app.js", "text/javascript; charset=utf-8"),
    "login.js": ("login.js", "text/javascript; charset=utf-8"),
    "icons/icon-192.png": ("icons/icon-192.png", "image/png"),
    "icons/icon-512.png": ("icons/icon-512.png", "image/png"),
    "icons/icon-maskable-512.png": ("icons/icon-maskable-512.png", "image/png"),
}


def assert_never_http_public(bindings: List[str], ssl_ctx: Any) -> None:
    """Refuse a binding that would put plain HTTP on a network, or anything on the internet.

    :param bindings: the addresses to listen on.
    :param ssl_ctx: the TLS context, or None for plain HTTP.
    :raises ValueError: for a public address (``0.0.0.0`` and ``::`` included),
        or a non-loopback address without TLS.
    """
    for address in bindings:
        if netif.is_public(address):
            raise ValueError(f"refusing to listen on public address {address}")
        if ssl_ctx is None and not netif.is_loopback(address):
            raise ValueError(f"refusing plain HTTP on non-loopback address {address}")


@dataclass
class DashboardContext:
    """Everything the web app needs, in one place.

    :param bridge: the :class:`QueueBridge` (``call(op, ctx, **args)``).
    :param hub: the event hub.
    :param session: the dashboard session record (credentials hash, expiry).
    :param scheme: ``https`` or ``http`` (loopback behind a tunnel).
    :param port: the listening port, for the allowed origins.
    """

    bridge: Any
    hub: EventHub
    session: DashboardSession
    scheme: str = "https"
    port: int = 0
    mode: str = "local"
    store: auth.SessionStore = field(default_factory=auth.SessionStore)
    limiter: auth.RateLimiter = field(default_factory=auth.RateLimiter)
    figures: figures.FigureRegistry = field(default_factory=figures.FigureRegistry)
    hosts: Set[str] = field(default_factory=lambda: {"localhost", "127.0.0.1", "::1"})
    extra_origins: Set[str] = field(default_factory=set)
    say: Callable[[str, bool], None] = lambda text, problem: None
    screenshot_nonce: str = ""
    clock: Callable[[], float] = time.time
    version: str = ""

    def __post_init__(self) -> None:
        """Remember the record file time, so only later changes count."""
        try:
            self._stamp = (self.session.directory / "session.json").stat().st_mtime_ns
        except OSError:
            self._stamp = 0

    # -------------------------------------------------- allowed names ---

    def allow_host(self, host: str) -> None:
        """Accept requests addressed to ``host``.

        :param host: a Host header value to accept.
        """
        self.hosts.add(host.lower().strip("[]"))

    def origins(self) -> Set[str]:
        """Every origin a state-changing request may come from."""
        found = set(self.extra_origins)
        for host in self.hosts:
            shown = f"[{host}]" if ":" in host else host
            found.add(_origin(self.scheme, shown, self.port))
        return found

    def revoke(self) -> str:
        """Sign every device out, set a new password and clear the lockouts.

        :returns: the new password (shown once; only its hash is kept).
        """
        password = auth.new_password()
        self.session.password_hash = auth.hash_password(password)
        self.session.save()
        self.store.drop_all()
        self.limiter.reset()
        return password

    def reload_if_changed(self) -> bool:
        """Follow ``spacr run dashboard --revoke`` / ``--purge`` done from another process.

        :returns: False when the session folder is gone (purged): the page is dead.
        """
        path = self.session.directory / "session.json"
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return False
        if stamp == getattr(self, "_stamp", stamp):
            self._stamp = stamp
            return True
        self._stamp = stamp
        fresh = DashboardSession.load(self.session.directory)
        if fresh is not None and fresh.password_hash != self.session.password_hash:
            self.session.password_hash = fresh.password_hash
            self.store.drop_all()
            self.limiter.reset()
            self.say("Dashboard: the password was changed from the command line; "
                     "every device was signed out.", False)
        return True

    def log(self, request: web.Request, status: int) -> None:
        """One JSON line in ``access.log``: no cookies, no query, no body.

        :param request: the request answered.
        :param status: the HTTP status sent.
        """
        line = json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())),
            "ip": _client_ip(request, self), "method": request.method,
            "path": request.path[:200], "status": status,
            "ua": request.headers.get("User-Agent", "")[:120]})
        try:
            path = self.session.directory / "access.log"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass


def _origin(scheme: str, host: str, port: int) -> str:
    """Normalised ``scheme://host[:port]``."""
    default = 443 if scheme == "https" else 80
    return f"{scheme}://{host.lower()}" + ("" if not port or port == default else f":{port}")


def _origin_of(url: str) -> str:
    """The normalised origin of a URL, ``""`` when it has none."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if not parts.scheme or not host:
            return ""
        shown = f"[{host}]" if ":" in host else host
        return _origin(parts.scheme, shown, parts.port or 0)
    except ValueError:
        return ""


def _client_ip(request: web.Request, ctx: DashboardContext) -> str:
    """The address of the client; a tunnel header is trusted only from loopback in remote mode."""
    remote = request.remote or "?"
    if ctx.mode == "remote" and netif.is_loopback(remote):
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded.strip():
            return forwarded.split(",")[-1].strip()[:64]
    return remote


def _error(status: int, message: str, **extra: Any) -> web.Response:
    """A JSON error body; the message never carries a path or a stack."""
    headers = {k: str(v) for k, v in (extra.pop("headers", None) or {}).items()}
    return web.json_response({"error": message, **extra}, status=status, headers=headers)


def _session_cookie(response: web.Response, sid: str, deadline: float, now: float) -> None:
    """Set the session cookie: Secure, HttpOnly, SameSite=Strict, host-only."""
    response.set_cookie(COOKIE, sid, secure=True, httponly=True, samesite="Strict",
                        path="/", max_age=max(1, int(deadline - now)))


# ----------------------------------------------------------- middlewares ---

def _middlewares(ctx: DashboardContext):
    """The middleware chain, outermost first."""

    @web.middleware
    async def access_log(request, handler):
        """Log every request, whatever happens."""
        status = 500
        try:
            response = await handler(request)
            status = response.status
            return response
        except web.HTTPException as exc:
            status = exc.status
            raise
        finally:
            ctx.log(request, status)

    @web.middleware
    async def headers(request, handler):
        """Security headers on every response, errors included."""
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            response = _error(exc.status, exc.reason or "error")
        response.headers.setdefault("Content-Security-Policy", _CSP)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.path.startswith("/api/") or request.path == "/login":
            response.headers["Cache-Control"] = "no-store"
        if ctx.mode == "remote" or ctx.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=86400"
        return response

    @web.middleware
    async def host_check(request, handler):
        """Only our own names may address the server (anti DNS rebinding)."""
        raw = request.headers.get("Host", "")
        host = urlsplit("//" + raw).hostname if raw else None
        if not host or host.lower() not in ctx.hosts:
            return _error(421, "Misdirected request")
        return await handler(request)

    @web.middleware
    async def authenticate(request, handler):
        """Every /api/ route but login needs a live session."""
        request[_SID] = request.cookies.get(COOKIE, "")
        request[_ENTRY] = None
        path = request.path
        if (path.startswith("/api/") or path == "/login") and not ctx.reload_if_changed():
            ctx.store.drop_all()
            return _error(503, "This dashboard was removed.")
        if path.startswith("/api/") and path != "/api/login" and path != "/api/test-login":
            entry = ctx.store.get(request[_SID])
            if entry is None:
                return _error(401, "Sign in")
            request[_ENTRY] = entry
        return await handler(request)

    @web.middleware
    async def csrf(request, handler):
        """State changes need the session CSRF token and an allowed Origin."""
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.path != "/api/login":
            entry = request.get(_ENTRY)
            if entry is None or not auth.csrf_matches(entry["csrf"],
                                                      request.headers.get("X-CSRF-Token")):
                return _error(403, "Forbidden")
            if not _origin_ok(request, ctx):
                return _error(403, "Forbidden")
        return await handler(request)

    @web.middleware
    async def rate(request, handler):
        """30 requests a second per session."""
        entry = request.get(_ENTRY)
        if entry is not None and not ctx.limiter.allow_api(request[_SID]):
            return _error(429, "Slow down", headers={"Retry-After": 1})
        return await handler(request)

    return [access_log, headers, host_check, authenticate, csrf, rate]


def _origin_ok(request: web.Request, ctx: DashboardContext) -> bool:
    """True when Origin (or, lacking it, Referer) is one of ours."""
    given = request.headers.get("Origin")
    if given is None:
        given = request.headers.get("Referer", "")
    return bool(given) and _origin_of(given) in ctx.origins()


# --------------------------------------------------------------- app ---

def build_app(ctx: DashboardContext) -> web.Application:
    """Make the aiohttp application for ``ctx``.

    :param ctx: the shared state.
    """
    app = web.Application(middlewares=_middlewares(ctx), client_max_size=64 * 1024)
    app[_STREAMS] = set()
    routes = web.RouteTableDef()

    async def call(request: web.Request, op: str, **args: Any) -> Any:
        """Run one whitelisted operation on the controller thread."""
        actor = f"({_client_ip(request, ctx)})"
        try:
            future = ctx.bridge.call(op, service.ServiceContext(actor=actor), **args)
            return await asyncio.wait_for(asyncio.wrap_future(future), 30)
        except service.ServiceError as exc:
            raise _Refused(exc) from None
        except asyncio.TimeoutError:
            raise _Refused(service.ServiceError("The computer did not answer in time.", 504)) from None

    class _Refused(Exception):
        """A refused operation, turned into a JSON response by ``guard``."""

        def __init__(self, error: service.ServiceError):
            """Keep the service error."""
            super().__init__(error.message)
            self.error = error

    def guard(fn: Callable[[web.Request], Awaitable[web.Response]]):
        """Turn a refused operation into its JSON error."""

        async def wrapper(request: web.Request) -> web.Response:
            """Run the handler."""
            try:
                return await fn(request)
            except _Refused as refused:
                err = refused.error
                extra = {"problems": err.problems} if err.problems else {}
                return _error(err.status, err.message, **extra)
        return wrapper

    async def body(request: web.Request) -> Dict[str, Any]:
        """The JSON object of a request body."""
        try:
            data = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise _Refused(service.ServiceError("The request was not JSON.", 400)) from None
        if not isinstance(data, dict):
            raise _Refused(service.ServiceError("The request was not a JSON object.", 400))
        return data

    def static_file(name: str, ctype: str, headers: Optional[Dict[str, str]] = None) -> web.Response:
        """A file of the package ``static`` folder."""
        try:
            data = (STATIC_DIR / name).read_bytes()
        except OSError:
            return _error(404, "Not found")
        return web.Response(body=data, content_type=ctype.split(";")[0],
                            charset="utf-8" if "charset" in ctype else None,
                            headers=headers or {})

    # ---- public shell ---------------------------------------------------

    @routes.get("/")
    async def index(request):
        """The page shell; it holds no data."""
        return static_file("index.html", "text/html; charset=utf-8")

    @routes.get("/login")
    async def login_page(request):
        """The sign-in page, with its short-lived login nonce cookie."""
        response = static_file("login.html", "text/html; charset=utf-8")
        response.set_cookie(LOGIN_COOKIE, ctx.store.new_login_nonce(), secure=True,
                            httponly=True, samesite="Strict", path="/", max_age=600)
        return response

    @routes.get("/static/{name:.+}")
    async def static(request):
        """Fixed static names only."""
        entry = _STATIC.get(request.match_info["name"])
        if entry is None:
            return _error(404, "Not found")
        return static_file(entry[0], entry[1])

    @routes.get("/sw.js")
    async def service_worker(request):
        """The offline shell worker."""
        return static_file("sw.js", "text/javascript; charset=utf-8",
                           {"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"})

    @routes.get("/manifest.webmanifest")
    async def manifest(request):
        """The app manifest, named after this machine."""
        machine = ctx.session.machine
        icons = [{"src": "/static/icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
                 {"src": "/static/icons/icon-512.png", "sizes": "512x512", "type": "image/png"},
                 {"src": "/static/icons/icon-maskable-512.png", "sizes": "512x512",
                  "type": "image/png", "purpose": "maskable"}]
        data = {"name": f"spaCR Run - {machine}", "short_name": "spaCR", "start_url": "/",
                "scope": "/", "display": "standalone", "theme_color": "#0b1a4a",
                "background_color": "#0b1020", "icons": icons}
        return web.Response(text=json.dumps(data), content_type="application/manifest+json")

    @routes.get("/healthz")
    async def healthz(request):
        """The session nonce, so a tunnel can be checked end to end."""
        return web.json_response({"nonce": ctx.session.nonce})

    # ---- login / logout -------------------------------------------------

    @routes.post("/api/login")
    async def login(request):
        """Sign in; one uniform failure message; scrypt always runs."""
        ip = _client_ip(request, ctx)
        if ctx.limiter.global_locked:
            return _error(429, "Sign-in is switched off. Run `spacr run dashboard --revoke` on the computer.")
        wait = ctx.limiter.retry_after(ip)
        if wait:
            return _error(429, "Too many tries. Wait and try again.", headers={"Retry-After": wait})
        if not _origin_ok(request, ctx) or not ctx.store.login_nonce_ok(
                request.cookies.get(LOGIN_COOKIE)):
            return _error(403, "Forbidden")
        try:
            data = await body(request)
        except _Refused as refused:
            return _error(refused.error.status, refused.error.message)
        name, password = data.get("username"), data.get("password")
        if not isinstance(name, str) or not isinstance(password, str) or len(password) > 512:
            return _error(400, "Enter a name and a password.")
        loop = asyncio.get_running_loop()
        good_password = await loop.run_in_executor(
            None, auth.verify_password, password, ctx.session.password_hash)
        good_name = hmac.compare_digest(name.encode("utf-8"), ctx.session.username.encode("utf-8"))
        if not (good_password and good_name):
            ctx.limiter.record_failure(ip)
            ctx.say(f"Dashboard: a failed sign-in from {ip}.", True)
            return _error(401, "Wrong name or password")
        ctx.limiter.record_success(ip)
        deadline = ctx.session.login_deadline().timestamp()
        sid, token = ctx.store.create(ip, deadline)
        ctx.say(f"Dashboard: {ip} signed in.", False)
        response = web.json_response({"csrf": token, "machine": ctx.session.machine})
        _session_cookie(response, sid, deadline, ctx.clock())
        return response

    @routes.post("/api/logout")
    async def logout(request):
        """Sign this browser out."""
        ctx.store.drop(request[_SID])
        response = web.json_response({"ok": True})
        response.del_cookie(COOKIE, path="/")
        return response

    @routes.post("/api/logout-all")
    async def logout_all(request):
        """Sign every device out."""
        count = ctx.store.drop_all()
        ctx.say(f"Dashboard: {_client_ip(request, ctx)} signed out all {count} devices.", False)
        response = web.json_response({"ok": True, "count": count})
        response.del_cookie(COOKIE, path="/")
        return response

    @routes.get("/api/me")
    async def me(request):
        """Who this page is, and its CSRF token."""
        entry = request[_ENTRY]
        s = ctx.session
        return web.json_response({
            "csrf": entry["csrf"], "machine": s.machine, "mode": ctx.mode,
            "public_url": s.public_url, "expires": s.expires, "version": ctx.version})

    # ---- reading ----------------------------------------------------------

    @routes.get("/api/state")
    @guard
    async def state(request):
        """The queue now; with ``?since=N`` also the events after N (polling)."""
        data = await call(request, "snapshot")
        data["seq"] = ctx.hub.seq
        if "since" in request.query:
            try:
                data["events"] = ctx.hub.since(int(request.query["since"]))
            except ValueError:
                return _error(400, "since must be a number")
        return web.json_response(data)

    @routes.get("/api/events")
    async def events(request):
        """Server-sent events with Last-Event-ID resume and a 15 s keep-alive."""
        response = web.StreamResponse(headers={
            "Content-Type": "text/event-stream", "Cache-Control": "no-store",
            "X-Accel-Buffering": "no"})
        await response.prepare(request)
        task = asyncio.current_task()
        app[_STREAMS].add(task)
        try:
            raw = request.headers.get("Last-Event-ID", "")
            last = int(raw) if raw.isdigit() else -1
            if last < 0 or last + 1 < ctx.hub.oldest():
                try:
                    snap = await call(request, "snapshot")
                except _Refused:
                    return response
                last = ctx.hub.seq
                snap["seq"] = last
                await response.write(_sse(last, "state", snap))
            idle = 0.0
            while True:
                if ctx.store.get(request[_SID]) is None:
                    break
                news = await ctx.hub.wait(last, 5.0)
                if news:
                    idle = 0.0
                    for item in news:
                        await response.write(_sse(item["seq"], item["kind"], item["data"]))
                        last = item["seq"]
                else:
                    idle += 5.0
                    if idle >= 15.0:
                        idle = 0.0
                        await response.write(b": keep-alive\n\n")
        except (ConnectionResetError, asyncio.CancelledError, ConnectionError):
            pass
        finally:
            app[_STREAMS].discard(task)
        return response

    @routes.get("/api/modules")
    @guard
    async def modules(request):
        """The modules the dock lists."""
        return web.json_response(await call(request, "modules"))

    @routes.get("/api/jobs/{id}/settings")
    @guard
    async def job_settings(request):
        """The settings of a job."""
        return web.json_response(await call(request, "settings", id=request.match_info["id"]))

    @routes.get("/api/jobs/{id}/log")
    @guard
    async def job_log(request):
        """The log of a job, from a byte offset (the tail when none is given)."""
        info = await call(request, "job_info", id=request.match_info["id"])
        path = info.get("log_path") or ""
        loop = asyncio.get_running_loop()
        try:
            offset = int(request.query["from"]) if "from" in request.query else None
        except ValueError:
            return _error(400, "from must be a number")

        def read() -> Dict[str, Any]:
            """Read up to 256 KiB."""
            if not path or not os.path.isfile(path):
                return {"text": "", "next": 0}
            size = os.path.getsize(path)
            start = max(0, size - _MAX_LOG) if offset is None else max(0, min(offset, size))
            with open(path, "rb") as handle:
                handle.seek(start)
                raw = handle.read(_MAX_LOG)
            return {"text": raw.decode("utf-8", errors="replace"), "next": start + len(raw)}

        return web.json_response(await loop.run_in_executor(None, read))

    @routes.get("/api/jobs/{id}/figures")
    @guard
    async def job_figures(request):
        """The figures a job wrote."""
        info = await call(request, "job_info", id=request.match_info["id"])
        loop = asyncio.get_running_loop()
        listing = await loop.run_in_executor(None, figures.list_for, info, ctx.figures)
        return web.json_response(listing)

    @routes.get("/api/jobs/{id}/figures/{fid}")
    @guard
    async def job_figure(request):
        """One figure by the opaque id from the listing."""
        fid = request.match_info["fid"]
        if not _FID_RE.match(fid):
            return _error(404, "Not found")
        await call(request, "job_info", id=request.match_info["id"])
        found = ctx.figures.resolve(request.match_info["id"], fid)
        if found is None:
            return _error(404, "Not found")
        path, ctype = found
        headers = {"Content-Disposition": "inline"}
        if ctype == "image/svg+xml":
            headers["Content-Security-Policy"] = "sandbox"
        return web.FileResponse(path, headers={**headers, "Content-Type": ctype})

    # ---- changing ---------------------------------------------------------

    def post(path: str, op: str, *, with_body: bool = False, method: str = "POST",
             fixed: Optional[Dict[str, Any]] = None):
        """Register a state-changing route that calls one operation."""

        @guard
        async def handler(request):
            """Call the operation."""
            args: Dict[str, Any] = dict(fixed or {})
            if "id" in request.match_info:
                args["id"] = request.match_info["id"]
            if with_body:
                args.update(await body(request))
                if "id" in request.match_info:
                    args["id"] = request.match_info["id"]
            return web.json_response(await call(request, op, **args))

        app.router.add_route(method, path, handler)

    post("/api/jobs", "add_job", with_body=True)
    post("/api/jobs/{id}/duplicate", "duplicate")
    post("/api/jobs/{id}", "remove", method="DELETE")
    post("/api/jobs/{id}/move", "move", with_body=True)
    post("/api/jobs/{id}/settings", "edit_settings", with_body=True)
    post("/api/jobs/{id}/run", "run")
    post("/api/jobs/{id}/run-from", "run_from")
    post("/api/jobs/{id}/rerun", "rerun")
    post("/api/jobs/{id}/stop", "stop")
    post("/api/queue/pause", "pause")
    post("/api/queue/resume", "resume")

    if ctx.screenshot_nonce:  # evidence only; absent unless SPACR_DASHBOARD_SCREENSHOT=1
        @routes.get("/api/test-login")
        async def test_login(request):
            """Give the screenshot browser a session (127.0.0.1 and a nonce only)."""
            if (not netif.is_loopback(request.remote or "")
                    or not hmac.compare_digest(request.query.get("nonce", ""), ctx.screenshot_nonce)):
                return _error(404, "Not found")
            sid, _ = ctx.store.create(request.remote or "")
            target = request.query.get("to", "/")
            if not target.startswith("/") or target.startswith("//"):
                target = "/"
            response = web.HTTPFound(target)
            response.set_cookie(COOKIE, sid, secure=True, httponly=True, samesite="Strict", path="/")
            return response

    app.add_routes(routes)

    async def on_shutdown(_app: web.Application) -> None:
        """End the event streams."""
        for task in list(_app[_STREAMS]):
            task.cancel()

    app.on_shutdown.append(on_shutdown)
    return app


def _sse(seq: int, kind: str, data: Any) -> bytes:
    """One server-sent event."""
    return f"id: {seq}\nevent: {kind}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


# ----------------------------------------------------------- the thread ---

class DashboardServer:
    """The aiohttp app on one daemon thread with its own event loop.

    :param ctx: the shared state.
    :param bind: addresses to listen on (never public; HTTP only on loopback).
    :param ssl_context: TLS for the non-loopback addresses (and loopback).
    :param port: 0 picks the first free port of ``port_range``.
    :param port_range: the ports tried; None lets the system choose (tests).
    """

    def __init__(self, ctx: DashboardContext, bind: List[str],
                 ssl_context: Optional[ssl.SSLContext] = None, port: int = 0,
                 port_range: Optional[range] = PORT_RANGE):
        """Check the bindings; nothing listens until :meth:`start`."""
        assert_never_http_public(list(bind), ssl_context)
        self.ctx = ctx
        self.bind = list(bind)
        self.ssl_context = ssl_context
        self.port = port
        self._range = port_range
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._runner: Optional[web.AppRunner] = None
        self._ready = threading.Event()
        self._error: Optional[BaseException] = None

    def start(self, timeout: float = 15.0) -> int:
        """Start listening; returns the port. Raises when nothing could bind."""
        self._thread = threading.Thread(target=self._main, name="spacr-dashboard", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout) or self._error is not None:
            self.stop()
            raise RuntimeError(f"the dashboard could not start: {self._error}")
        return self.port

    def _candidates(self) -> List[int]:
        """The ports to try."""
        if self.port:
            return [self.port]
        return list(self._range) if self._range else [0]

    def _main(self) -> None:
        """Thread body: bind, serve, clean up."""
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001 - reported to start()
            self._error = exc
            self._ready.set()
            return
        try:
            loop.run_forever()
        finally:
            try:
                loop.run_until_complete(self._runner.cleanup())
            except Exception:  # noqa: BLE001
                pass
            loop.close()

    async def _serve(self) -> None:
        """Bind every address on one port."""
        app = build_app(self.ctx)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await runner.setup()
        last: Optional[BaseException] = None
        for port in self._candidates():
            sites: List[web.TCPSite] = []
            try:
                chosen = port
                for address in self.bind:
                    site = web.TCPSite(runner, address, chosen, ssl_context=self.ssl_context)
                    await site.start()
                    sites.append(site)
                    if not chosen:
                        chosen = site._server.sockets[0].getsockname()[1]
                self.port = chosen
                self.ctx.port = chosen
                self._runner = runner
                self._ready.set()
                return
            except OSError as exc:
                last = exc
                for site in sites:
                    await site.stop()
        await runner.cleanup()
        raise last or OSError("no free port")

    def stop(self) -> None:
        """Stop listening and end the thread (idempotent)."""
        loop, thread = self._loop, self._thread
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(10)
        self._thread = None
