"""Run dashboard (1118) step 5: the web server and every security control.

The HTTP client runs on a worker thread while the test thread keeps the Qt
event loop going, so requests reach the real controller through the real
bridge, exactly as in the app. Everything listens on 127.0.0.1, ephemeral
ports, plain HTTP (loopback only); nothing touches /nas_mnt.
"""
from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import socket
from http.cookies import SimpleCookie
from pathlib import Path

import pytest

from spacr import batch as bt
from spacr.run_dashboard import auth, server, service, session
from spacr.run_dashboard.events import EventHub
from spacr.run_dashboard.qt_bridge import QueueBridge
from tests.qt.test_job_queue_1116 import (  # noqa: F401
    FakeRunner, _plate, _ready_job, _spacr_home, make_controller)

PASSWORD = "correct-horse-battery-staple-1118"


class _Pool:
    """Daemon threads, so a stuck request can never keep the test process alive."""

    @staticmethod
    def submit(fn, *args):
        """Run ``fn`` on a daemon thread; returns a future."""
        import threading

        future = concurrent.futures.Future()

        def work():
            try:
                future.set_result(fn(*args))
            except BaseException as exc:  # noqa: BLE001
                future.set_exception(exc)

        threading.Thread(target=work, daemon=True).start()
        return future


_POOL = _Pool()


class Dash:
    """A running dashboard on loopback plus a tiny HTTP client."""

    def __init__(self, qtbot, ctl, tmp_path):
        self.qtbot, self.ctl = qtbot, ctl
        self.now = [1_000_000.0]
        self.hub = EventHub()
        self.bridge = QueueBridge(ctl, self.hub)
        sess = session.new_session(tmp_path / "dash", machine="testbox")
        sess.password_hash = auth.hash_password(PASSWORD)
        sess.save()
        self.session = sess
        self.ctx = server.DashboardContext(
            bridge=self.bridge, hub=self.hub, session=sess, scheme="http", mode="local",
            store=auth.SessionStore(clock=lambda: self.now[0]),
            limiter=auth.RateLimiter(clock=lambda: self.now[0]),
            clock=lambda: self.now[0])
        self.ctx.say = lambda text, problem: self.said.append(text)
        self.said = []
        self.srv = server.DashboardServer(self.ctx, ["127.0.0.1"], None, port_range=None)
        self.port = self.srv.start()
        self.origin = f"http://127.0.0.1:{self.port}"
        self.cookie = ""
        self.csrf = ""

    def req(self, method, path, body=None, headers=None, cookie=True, csrf=True,
            origin=True, host=None, raw_body=None):
        """One request; returns ``(status, headers, bytes)``."""
        head = {"Host": host or f"127.0.0.1:{self.port}"}
        if origin:
            head["Origin"] = self.origin
        if cookie and self.cookie:
            head["Cookie"] = self.cookie
        if csrf and self.csrf and method not in ("GET", "HEAD"):
            head["X-CSRF-Token"] = self.csrf
        head.update(headers or {})
        payload = raw_body if raw_body is not None else (
            None if body is None else json.dumps(body).encode())
        if payload is not None:
            head["Content-Type"] = "application/json"

        def go():
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for key, value in head.items():
                conn.putheader(key, value)
            conn.putheader("Content-Length", str(len(payload or b"")))
            conn.endheaders(payload)
            resp = conn.getresponse()
            data = resp.read()
            out = (resp.status, dict(resp.getheaders()), data, resp.msg.get_all("Set-Cookie") or [])
            conn.close()
            return out

        fut = _POOL.submit(go)
        self.qtbot.waitUntil(fut.done, timeout=30000)
        status, hdrs, data, cookies = fut.result()
        self.last_cookies = cookies
        return status, hdrs, data

    def json(self, *args, **kw):
        """A request whose body is JSON."""
        status, hdrs, data = self.req(*args, **kw)
        try:
            return status, json.loads(data or b"null")
        except ValueError:
            return status, data

    def login(self, password=PASSWORD, username=None, nonce=True, **kw):
        """Sign in; keeps the cookie and CSRF token on success."""
        self.cookie = ""
        status, _h, _d = self.req("GET", "/login", cookie=False)
        jar = SimpleCookie()
        for line in self.last_cookies:
            jar.load(line)
        login_cookie = f"{server.LOGIN_COOKIE}={jar[server.LOGIN_COOKIE].value}" if nonce else ""
        self.cookie = login_cookie
        status, data = self.json("POST", "/api/login", {
            "username": username or self.session.username, "password": password},
            csrf=False, **kw)
        if status == 200:
            jar = SimpleCookie()
            for line in self.last_cookies:
                jar.load(line)
            self.cookie = f"{server.COOKIE}={jar[server.COOKIE].value}"
            self.csrf = data["csrf"]
        else:
            self.cookie = ""
        return status, data

    def close(self):
        """Stop the server."""
        self.bridge.close()
        self.srv.stop()


@pytest.fixture
def dash(make_controller, qtbot, tmp_path):
    ctl = make_controller()
    d = Dash(qtbot, ctl, tmp_path)
    d.job = _ready_job(ctl, tmp_path, "PlateA")
    d.plate = tmp_path / "PlateA"
    yield d
    d.close()
    assert not d.srv._thread


API_GET = ["/api/state", "/api/events", "/api/me", "/api/modules", "/api/jobs/mask-1/log",
           "/api/jobs/mask-1/settings", "/api/jobs/mask-1/figures", "/api/jobs/mask-1/figures/0123456789abcdef"]
API_POST = [("POST", "/api/jobs", {"module": "mask", "folder": "/x"}),
            ("POST", "/api/jobs/mask-1/duplicate", None), ("DELETE", "/api/jobs/mask-1", None),
            ("POST", "/api/jobs/mask-1/move", {"index": 0}),
            ("POST", "/api/jobs/mask-1/settings", {"values": {"a": 1}}),
            ("POST", "/api/jobs/mask-1/run", None), ("POST", "/api/jobs/mask-1/run-from", None),
            ("POST", "/api/jobs/mask-1/rerun", None), ("POST", "/api/jobs/mask-1/stop", None),
            ("POST", "/api/queue/pause", None), ("POST", "/api/queue/resume", None),
            ("POST", "/api/logout", None), ("POST", "/api/logout-all", None)]


def test_no_auth_api_returns_401(dash):
    for path in API_GET:
        status, _ = dash.json("GET", path, cookie=False)
        assert status == 401, path
    for method, path, body in API_POST:
        status, _ = dash.json(method, path, body, cookie=False, csrf=False)
        assert status == 401, path
    assert dash.json("GET", "/api/no-such-route", cookie=False)[0] == 401


def test_unknown_route_404_when_signed_in(dash):
    assert dash.login()[0] == 200
    assert dash.json("GET", "/api/no-such-route")[0] == 404
    assert dash.json("GET", "/etc/passwd")[0] == 404


def test_post_without_csrf_403(dash):
    assert dash.login()[0] == 200
    for method, path, body in API_POST:
        status, _ = dash.json(method, path, body, csrf=False)
        assert status == 403, path


def test_post_wrong_csrf_403(dash):
    assert dash.login()[0] == 200
    for method, path, body in API_POST:
        status, _ = dash.json(method, path, body, headers={"X-CSRF-Token": "nope" * 8})
        assert status == 403, path


def test_post_bad_origin_403(dash):
    assert dash.login()[0] == 200
    for origin in ("http://evil.example", "http://127.0.0.1:1", "null", "https://127.0.0.1:%d" % dash.port):
        status, _ = dash.json("POST", "/api/queue/pause", headers={"Origin": origin}, origin=False)
        assert status == 403, origin
    status, _ = dash.json("POST", "/api/queue/pause", origin=False)
    assert status == 403                                   # no Origin, no Referer
    status, _ = dash.json("POST", "/api/queue/pause", origin=False,
                          headers={"Referer": dash.origin + "/x"})
    assert status != 403                                   # a same-origin Referer will do


def test_get_never_mutates(dash):
    assert dash.login()[0] == 200
    before = json.dumps(dash.ctl.snapshot(), sort_keys=True)
    for path in ("/api/state", "/api/me", "/api/modules", "/api/jobs/mask-1/log",
                 "/api/jobs/mask-1/settings", "/api/jobs/mask-1/figures", "/", "/login",
                 "/healthz", "/api/queue/pause", "/api/jobs/mask-1/stop", "/api/jobs/mask-1/run"):
        dash.req("GET", path)
        assert json.dumps(dash.ctl.snapshot(), sort_keys=True) == before, path
    assert not dash.ctl.paused and dash.ctl.running_id() == ""


def test_login_wrong_password_uniform_error(dash):
    wrong_pw = dash.login("nope")
    wrong_user = dash.login(username="spacr-zzzz")
    assert wrong_pw == wrong_user == (401, {"error": "Wrong name or password"})
    assert dash.login()[0] == 200


def test_login_needs_the_login_nonce_and_origin(dash):
    assert dash.login(nonce=False)[0] == 403
    assert dash.login(origin=False)[0] == 403


def test_password_hash_is_scrypt_and_plaintext_not_on_disk(dash):
    assert dash.login()[0] == 200
    assert dash.session.password_hash.startswith("scrypt$")
    for path in Path(dash.session.directory).rglob("*"):
        if path.is_file():
            assert PASSWORD.encode() not in path.read_bytes(), path
    assert oct(os.stat(dash.session.directory / "access.log").st_mode & 0o777) == "0o600"
    log = (dash.session.directory / "access.log").read_text()
    assert PASSWORD not in log and "Cookie" not in log and "?" not in log.split("\n")[0].split('"path"')[1][:30]


def test_lockout_after_5_failures_429_with_retry_after(dash):
    for _ in range(5):
        assert dash.login("bad")[0] == 401
    status, _h, _d = dash.req("POST", "/api/login", {"username": "x", "password": "y"}, csrf=False)
    assert status == 429 and int(_h["Retry-After"]) > 0
    assert dash.login()[0] == 429                          # even the right password
    dash.now[0] += 901
    assert dash.login()[0] == 200


def test_global_failures_disable_login(dash):
    for i in range(50):
        dash.ctx.limiter.record_failure(f"10.0.0.{i}")
    assert dash.login()[0] == 429
    password = dash.ctx.revoke()
    assert dash.login(password)[0] == 200


def test_expired_session_401(dash):
    assert dash.login()[0] == 200
    assert dash.json("GET", "/api/me")[0] == 200
    dash.now[0] += auth.IDLE_SECONDS + 5
    assert dash.json("GET", "/api/me")[0] == 401
    assert dash.login()[0] == 200
    for _ in range(2):
        dash.now[0] += 11 * 3600
        assert dash.json("GET", "/api/me")[0] == 200       # active use keeps it idle-fresh
    dash.now[0] += 2 * 3600 + 100
    assert dash.json("GET", "/api/me")[0] == 401           # but the absolute limit ends it


def test_session_id_rotates_on_login(dash):
    assert dash.login()[0] == 200
    first = dash.cookie
    assert dash.login()[0] == 200
    assert dash.cookie != first


def test_revoke_drops_sessions_and_changes_password(dash):
    assert dash.login()[0] == 200
    old_hash = dash.session.password_hash
    new = dash.ctx.revoke()
    assert dash.json("GET", "/api/me")[0] == 401
    assert dash.session.password_hash != old_hash
    assert dash.login(PASSWORD)[0] == 401
    assert dash.login(new)[0] == 200


def test_logout_all_ends_every_session(dash):
    assert dash.login()[0] == 200
    other = auth.SessionStore  # noqa: F841
    assert dash.json("POST", "/api/logout-all")[0] == 200
    assert dash.json("GET", "/api/me")[0] == 401


def test_host_header_not_allowed_421(dash):
    assert dash.login()[0] == 200
    for host in ("evil.example", "evil.example:%d" % dash.port, "127.0.0.1.evil.example"):
        assert dash.req("GET", "/api/state", host=host)[0] == 421, host
        assert dash.req("GET", "/", host=host, cookie=False)[0] == 421


def test_security_headers_present(dash):
    assert dash.login()[0] == 200
    for path in ("/api/state", "/login", "/", "/nothing"):
        _s, h, _d = dash.req("GET", path)
        assert "default-src 'self'" in h["Content-Security-Policy"], path
        assert "frame-ancestors 'none'" in h["Content-Security-Policy"]
        assert h["X-Content-Type-Options"] == "nosniff" and h["Referrer-Policy"] == "no-referrer"
    assert dash.req("GET", "/api/state")[1]["Cache-Control"] == "no-store"
    assert "script-src" not in dash.req("GET", "/")[1]["Content-Security-Policy"].replace("default-src", "")


def test_cookie_flags(dash):
    dash.login()
    line = [c for c in dash.last_cookies if c.startswith(server.COOKIE)][0]
    for flag in ("Secure", "HttpOnly", "SameSite=Strict", "Path=/"):
        assert flag in line
    assert "Domain" not in line


def test_static_unknown_name_404(dash):
    for name in ("/static/nothing.js", "/static/../server.py", "/static/%2e%2e/server.py",
                 "/static/icons/../../auth.py", "/static//etc/passwd", "/static/index.html"):
        assert dash.req("GET", name, cookie=False)[0] == 404, name


def test_figure_path_traversal_404(dash, tmp_path):
    import time as _t
    figs = dash.plate / "out"
    figs.mkdir()
    (figs / "good.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"\x89PNG" + b"S" * 20)
    (figs / "evil.png").symlink_to(outside)
    assert dash.login()[0] == 200
    status, listing = dash.json("GET", f"/api/jobs/{dash.job.id}/figures")
    assert status == 200
    names = [f["name"] for f in listing]
    assert "out/good.png" in names and not any("evil" in n for n in names)
    fid = listing[names.index("out/good.png")]["id"]
    status, _h, data = dash.req("GET", f"/api/jobs/{dash.job.id}/figures/{fid}")
    assert status == 200 and data.startswith(b"\x89PNG") and _h["Content-Type"] == "image/png"
    for bad in ("../../etc/passwd", "%2e%2e%2f%2e%2e%2fetc%2fpasswd", "..", "/etc/passwd",
                "0123456789abcdef", "good.png", str(outside)):
        assert dash.req("GET", f"/api/jobs/{dash.job.id}/figures/{bad}")[0] == 404, bad
    # a symlink swapped in after listing is refused too
    (figs / "good.png").unlink()
    (figs / "good.png").symlink_to(outside)
    assert dash.req("GET", f"/api/jobs/{dash.job.id}/figures/{fid}")[0] == 404
    # a figure id of another job is not valid for this one
    assert dash.req("GET", "/api/jobs/mask-9/figures/%s" % fid)[0] == 404


def test_add_job_folder_outside_allowed_roots_403(dash, tmp_path):
    assert dash.login()[0] == 200
    other = _plate(tmp_path, "Other")
    inside = _plate(dash.plate, "sub")
    for folder in (str(other), "/", "/etc", str(Path.home()), str(dash.plate / ".." / "Other"),
                   str(tmp_path)):
        status, _ = dash.json("POST", "/api/jobs", {"module": "mask", "folder": folder})
        assert status == 403, folder
    assert len(dash.ctl.queue().jobs) == 1
    status, data = dash.json("POST", "/api/jobs", {"module": "mask", "folder": str(inside)})
    assert status == 200 and len(dash.ctl.queue().jobs) == 2
    status, _ = dash.json("POST", "/api/jobs", {"module": "not_a_module", "folder": str(inside)})
    assert status == 400


def test_owner_allowed_roots_extend_the_list(dash, tmp_path):
    other = _plate(tmp_path, "Other")
    dash.bridge._extra_roots = [str(other)]
    assert dash.login()[0] == 200
    assert dash.json("POST", "/api/jobs", {"module": "mask", "folder": str(other)})[0] == 200


def test_setting_path_outside_roots_rejected(dash, tmp_path):
    assert dash.login()[0] == 200
    for key, value in (("custom_model", "/etc/passwd"), ("custom_model", "../other/model.pth"),
                       ("custom_model", ["/etc/shadow"])):
        status, _ = dash.json("POST", f"/api/jobs/{dash.job.id}/settings", {"values": {key: value}})
        assert status == 403, (key, value)
    for key in ("overrides", "settings", "depends_on", "runner"):
        status, _ = dash.json("POST", f"/api/jobs/{dash.job.id}/settings", {"values": {key: "x=1"}})
        assert status == 403, key


def test_edit_settings_over_http_uses_the_one_writer(dash):
    assert dash.login()[0] == 200
    status, data = dash.json("GET", f"/api/jobs/{dash.job.id}/settings")
    assert status == 200 and "nucleus_channel" in data["values"] and data["editable"]
    assert "PlateA" not in json.dumps(data["values"].get("src", "")) or data["values"]["src"].startswith(".")
    status, data = dash.json("POST", f"/api/jobs/{dash.job.id}/settings",
                             {"values": {"nucleus_channel": "1"}})
    assert status == 200
    assert bt._read_job_settings(dash.job)["nucleus_channel"] == 1
    status, data = dash.json("POST", f"/api/jobs/{dash.job.id}/settings",
                             {"values": {"not_a_setting": 1}})
    assert status == 422 and data["problems"][0]["setting"] == "not_a_setting"


def test_run_stop_pause_resume_remove_duplicate_move(dash):
    assert dash.login()[0] == 200
    status, data = dash.json("POST", f"/api/jobs/{dash.job.id}/duplicate")
    assert status == 200 and len(dash.ctl.queue().jobs) == 2
    assert dash.json("POST", f"/api/jobs/{data['id']}/move", {"index": 0})[0] == 200
    assert dash.ctl.queue().jobs[0].id == data["id"]
    assert dash.json("DELETE", f"/api/jobs/{data['id']}")[0] == 200
    assert dash.json("POST", "/api/queue/pause")[0] == 409
    assert dash.json("POST", "/api/queue/resume")[0] == 409
    status, _ = dash.json("POST", f"/api/jobs/{dash.job.id}/run")
    assert status == 200
    dash.qtbot.waitUntil(lambda: dash.job.status == bt.STATUS_SUCCESS, timeout=10000)
    status, data = dash.json("POST", f"/api/jobs/{dash.job.id}/rerun")
    assert status == 200 and data["id"] != dash.job.id
    assert dash.json("POST", "/api/jobs/nope-1/stop")[0] == 404
    assert any("Dashboard" in n for n in dash.ctl.notices)


def test_bad_json_and_oversize_bodies(dash):
    assert dash.login()[0] == 200
    assert dash.req("POST", "/api/jobs", raw_body=b"{not json")[0] == 400
    assert dash.req("POST", "/api/jobs", raw_body=b"[1,2]")[0] == 400
    assert dash.req("POST", "/api/jobs", raw_body=b'{"module":"mask","folder":"' + b"a" * 70000 + b'"}')[0] == 413
    assert dash.json("POST", "/api/jobs/mask-1/move", {"index": -3})[0] == 400


def test_sse_resumes_from_last_event_id(dash):
    assert dash.login()[0] == 200
    for i in range(3):
        dash.hub.publish("console", {"job": "j", "text": f"line {i}", "error": False})
    last = dash.hub.seq

    def read(headers, want):
        conn = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=20)
        conn.putrequest("GET", "/api/events", skip_host=True)
        conn.putheader("Host", f"127.0.0.1:{dash.port}")
        conn.putheader("Cookie", dash.cookie)
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        resp = conn.getresponse()
        buf = b""
        while buf.count(b"\n\n") < want:
            chunk = resp.fp.readline()
            if not chunk:
                break
            buf += chunk
        conn.close()
        return resp.status, buf.decode()

    fut = _POOL.submit(read, {"Last-Event-ID": str(last - 2)}, 2)
    dash.qtbot.waitUntil(fut.done, timeout=15000)
    status, text = fut.result()
    assert status == 200
    assert "line 1" in text and "line 2" in text and "line 0" not in text
    assert f"id: {last}" in text
    fut = _POOL.submit(read, {}, 1)                        # no id: a fresh state first
    dash.qtbot.waitUntil(fut.done, timeout=15000)
    assert "event: state" in fut.result()[1]


def test_state_polling_fallback(dash):
    assert dash.login()[0] == 200
    dash.hub.publish("notice", {"text": "hi", "problem": False})
    status, data = dash.json("GET", "/api/state?since=0")
    assert status == 200 and data["machine"] and any(e["kind"] == "notice" for e in data["events"])
    assert dash.json("GET", "/api/state?since=abc")[0] == 400


def test_log_endpoint_reads_the_controller_log_only(dash, tmp_path):
    log = tmp_path / "joblog.txt"
    log.write_text("one\ntwo\n")
    dash.job.log_path = str(log)
    assert dash.login()[0] == 200
    status, data = dash.json("GET", f"/api/jobs/{dash.job.id}/log?from=4")
    assert status == 200 and data["text"] == "two\n" and data["next"] == 8
    assert dash.json("GET", f"/api/jobs/{dash.job.id}/log")[1]["text"] == "one\ntwo\n"
    assert dash.json("GET", "/api/jobs/..%2f..%2fetc/log")[0] in (400, 404)
    assert dash.json("GET", f"/api/jobs/{dash.job.id}/log?from=zz")[0] == 400


def test_never_http_on_public_address():
    with pytest.raises(ValueError):
        server.assert_never_http_public(["8.8.8.8"], None)
    with pytest.raises(ValueError):
        server.assert_never_http_public(["192.168.1.5"], None)
    with pytest.raises(ValueError):
        server.assert_never_http_public(["0.0.0.0"], object())
    with pytest.raises(ValueError):
        server.assert_never_http_public(["::"], object())
    with pytest.raises(ValueError):
        server.assert_never_http_public(["127.0.0.1", "8.8.8.8"], object())
    server.assert_never_http_public(["127.0.0.1"], None)
    server.assert_never_http_public(["127.0.0.1", "192.168.1.5"], object())


def test_server_refuses_to_construct_on_public_or_plain_lan(dash):
    with pytest.raises(ValueError):
        server.DashboardServer(dash.ctx, ["0.0.0.0"], None)
    with pytest.raises(ValueError):
        server.DashboardServer(dash.ctx, ["127.0.0.1", "192.168.1.5"], None)


def test_local_mode_never_binds_all_interfaces(dash):
    assert "0.0.0.0" not in dash.srv.bind and "::" not in dash.srv.bind
    probe = socket.socket()
    try:
        assert probe.connect_ex(("127.0.0.1", dash.port)) == 0
    finally:
        probe.close()
    lines = Path("/proc/net/tcp").read_text().splitlines()[1:]
    hexport = "%04X" % dash.port
    mine = [l.split()[1] for l in lines if l.split()[1].endswith(":" + hexport)]
    assert mine and all(a.startswith("0100007F") for a in mine)   # 127.0.0.1 only


def test_test_login_route_absent_by_default(dash):
    assert dash.req("GET", "/api/test-login?nonce=x", cookie=False)[0] == 404
    assert "test-login" not in [r.resource.canonical for r in server.build_app(dash.ctx).router.routes()
                                if hasattr(r.resource, "canonical")]


def test_manifest_and_sw_served_with_correct_types(dash):
    status, h, data = dash.req("GET", "/manifest.webmanifest", cookie=False)
    assert status == 200 and h["Content-Type"].startswith("application/manifest+json")
    manifest = json.loads(data)
    assert manifest["display"] == "standalone" and manifest["name"] == "spaCR Run - testbox"
    assert {i["sizes"] for i in manifest["icons"]} == {"192x192", "512x512"}
    status, h, data = dash.req("GET", "/sw.js", cookie=False)
    assert status == 200 and h["Content-Type"].startswith("text/javascript")
    assert h["Service-Worker-Allowed"] == "/" and b"/api/" in data
    for icon in manifest["icons"]:
        status, h, data = dash.req("GET", icon["src"], cookie=False)
        assert status == 200 and h["Content-Type"] == "image/png" and data.startswith(b"\x89PNG")


def test_shell_pages_are_public_and_have_no_inline_script_or_style(dash):
    import re
    for path in ("/", "/login"):
        status, h, data = dash.req("GET", path, cookie=False)
        assert status == 200 and h["Content-Type"].startswith("text/html")
        text = data.decode()
        assert not re.search(r"<script(?![^>]*\bsrc=)", text) and " style=" not in text
        assert "onclick=" not in text
    for name in ("app.js", "app.css", "login.js"):
        assert dash.req("GET", f"/static/{name}", cookie=False)[0] == 200
    js = dash.req("GET", "/static/app.js", cookie=False)[2].decode()
    assert "innerHTML" not in js and "eval(" not in js
    assert "Set-Cookie" in " ".join(dash.req("GET", "/login", cookie=False)[1])


def test_localstorage_use_is_guarded():
    js = (Path(server.STATIC_DIR) / "app.js").read_text()
    assert js.count("localStorage") == 2 and "catch (e)" in js


def test_revoke_from_another_process_signs_everyone_out(dash):
    assert dash.login()[0] == 200
    new = auth.new_password()
    other = session.DashboardSession.load(dash.session.directory)   # what the CLI does
    other.password_hash = auth.hash_password(new)
    other.save()
    assert dash.json("GET", "/api/me")[0] == 401
    assert dash.login(PASSWORD)[0] == 401
    assert dash.login(new)[0] == 200


def test_purge_from_another_process_kills_the_page(dash):
    import shutil
    assert dash.login()[0] == 200
    shutil.rmtree(dash.session.directory)
    assert dash.json("GET", "/api/me")[0] == 503
    assert dash.req("GET", "/login", cookie=False)[0] == 503
