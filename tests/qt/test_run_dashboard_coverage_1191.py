"""Run dashboard (1191): the web server, the service and the manager, driven for real.

Every request is a real HTTP request to a real server on 127.0.0.1 and an
ephemeral port, handled by the real bridge and the real Job queue controller
(its runner is the fake that runs nothing). Certificates are made in tmp_path.
Only the tunnel programs and the notification channels are replaced.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from spacr import batch as bt
from spacr.run_dashboard import auth, config, manager as mgr_mod, server, service, session, tunnel
from spacr.run_dashboard.events import EventHub
from tests.qt.test_job_queue_1116 import (  # noqa: F401
    FakeRunner, _plate, _ready_job, _spacr_home, make_controller)
from tests.qt.test_run_dashboard_server_1118 import PASSWORD, _POOL, Dash, dash  # noqa: F401


class Blocking:
    """A runner that holds a job open until the test lets it go."""

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()

    def __call__(self, job, settings_path, log_path):
        self.started.set()
        self.release.wait(30)
        return 0


@pytest.fixture
def busy(make_controller, qtbot, tmp_path):
    """A dashboard whose first job is running and held open, a second one waiting."""
    runner = Blocking()
    ctl = make_controller(threaded=True, runner=runner)
    d = Dash(qtbot, ctl, tmp_path)
    d.runner = runner
    d.first = _ready_job(ctl, tmp_path, "PlateA")
    d.second = _ready_job(ctl, tmp_path, "PlateB")
    assert d.login()[0] == 200
    assert d.json("POST", f"/api/jobs/{d.first.id}/run")[0] == 200
    qtbot.waitUntil(runner.started.is_set, timeout=15000)
    yield d
    runner.release.set()
    qtbot.waitUntil(lambda: not ctl._running, timeout=15000)
    d.close()


# ---------------------------------------------------------- sign in/out ---

def test_logout_ends_this_browser_and_logout_all_ends_every_one(dash):
    assert dash.login()[0] == 200
    first_cookie = dash.cookie
    assert dash.json("POST", "/api/logout")[1] == {"ok": True}
    assert dash.json("GET", "/api/me")[0] == 401
    assert dash.login()[0] == 200
    other = dash.cookie
    dash.cookie = first_cookie
    assert dash.login()[0] == 200
    status, data = dash.json("POST", "/api/logout-all")
    assert status == 200 and data["count"] >= 2
    dash.cookie = other
    assert dash.json("GET", "/api/me")[0] == 401


def test_the_sign_in_form_must_hold_a_json_object_with_two_texts(dash):
    for raw, want in ((b"{broken", 400), (b"[1]", 400), (b'{"username": 1, "password": "x"}', 400),
                      (b'{"username": "a"}', 400),
                      (json.dumps({"username": "a", "password": "p" * 600}).encode(), 400)):
        dash.cookie = ""
        status, _h, _d = dash.req("GET", "/login", cookie=False)
        from http.cookies import SimpleCookie

        jar = SimpleCookie()
        for line in dash.last_cookies:
            jar.load(line)
        dash.cookie = f"{server.LOGIN_COOKIE}={jar[server.LOGIN_COOKIE].value}"
        status, _h, _d = dash.req("POST", "/api/login", raw_body=raw, csrf=False)
        assert status == want, raw


def test_a_busy_client_is_told_to_slow_down(dash):
    dash.ctx.limiter = auth.RateLimiter(clock=lambda: dash.now[0], api_rate=2)
    assert dash.login()[0] == 200
    seen = [dash.req("GET", "/api/me")[0] for _ in range(6)]
    assert 429 in seen and seen[0] == 200
    status, headers, _ = dash.req("GET", "/api/me")
    assert status == 429 and headers["Retry-After"] == "1"


def test_a_tunnel_forwarded_address_is_trusted_only_in_remote_mode(dash):
    dash.ctx.mode = "remote"
    assert dash.login()[0] == 200
    assert dash.req("GET", "/api/me", headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.9"})[0] == 200
    dash.ctx.mode = "local"
    assert dash.req("GET", "/api/me", headers={"X-Forwarded-For": "9.9.9.9"})[0] == 200
    lines = (dash.session.directory / "access.log").read_text().splitlines()
    ips = [json.loads(line)["ip"] for line in lines if '"/api/me"' in line]
    assert ips[-2:] == ["203.0.113.9", "127.0.0.1"]
    dash.ctx.mode = "remote"
    assert dash.req("GET", "/api/me", headers={"X-Forwarded-For": "  "})[0] == 200


def test_an_operation_that_never_answers_gives_504(dash, monkeypatch):
    assert dash.login()[0] == 200
    import concurrent.futures

    real_wait_for = asyncio.wait_for
    monkeypatch.setattr(dash.bridge, "call", lambda *a, **k: concurrent.futures.Future())
    monkeypatch.setattr(asyncio, "wait_for", lambda aw, timeout: real_wait_for(aw, 0.3))
    status, data = dash.json("GET", "/api/modules")
    assert status == 504 and "did not answer" in data["error"]


# ------------------------------------------------------------- pages ---

def test_a_missing_page_file_is_a_404_not_a_crash(dash, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATIC_DIR", tmp_path / "empty")
    assert dash.req("GET", "/", cookie=False)[0] == 404
    assert dash.req("GET", "/sw.js", cookie=False)[0] == 404


def test_the_healthz_page_answers_with_the_nonce(dash):
    status, data = dash.json("GET", "/healthz", cookie=False)
    assert status == 200 and data == {"nonce": dash.session.nonce}


def test_origin_helpers_read_odd_input():
    assert server._origin_of("http://[::1") == ""
    assert server._origin_of("no-scheme") == ""
    assert server._origin_of("https://[::1]:8443/x") == "https://[::1]:8443"
    assert server._origin("https", "h", 443) == "https://h"


def test_a_context_for_a_session_without_a_record_still_starts(tmp_path):
    lone = session.DashboardSession(session_id="z", machine="m", created="", root=str(tmp_path))
    ctx = server.DashboardContext(bridge=None, hub=EventHub(), session=lone)
    assert ctx._stamp == 0
    assert ctx.reload_if_changed() is False                # nothing to follow
    ctx.allow_host("[::1]")
    assert "https://[::1]" in ctx.origins()


# ---------------------------------------------------------- the stream ---

def _read_stream(d, count, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", d.port, timeout=20)
    conn.putrequest("GET", "/api/events", skip_host=True)
    conn.putheader("Host", f"127.0.0.1:{d.port}")
    conn.putheader("Cookie", d.cookie)
    for key, value in (headers or {}).items():
        conn.putheader(key, value)
    conn.endheaders()
    resp = conn.getresponse()
    buf = b""
    if count is None:
        buf = resp.read()                                  # until the server ends the stream
    while count is not None and buf.count(b"\n\n") < count:
        line = resp.fp.readline()
        if not line:
            break
        buf += line
    conn.close()
    return buf.decode()


def test_a_quiet_stream_sends_keep_alive_lines_and_ends_when_the_session_does(dash):
    assert dash.login()[0] == 200

    async def quiet(seq, timeout):
        await asyncio.sleep(0.01)
        return []

    dash.hub.wait = quiet
    fut = _POOL.submit(_read_stream, dash, 2)             # the state, then a keep-alive
    dash.qtbot.waitUntil(fut.done, timeout=20000)
    text = fut.result()
    assert "event: state" in text and ": keep-alive" in text
    # a signed-out browser is let go: the stream ends by itself
    fut = _POOL.submit(_read_stream, dash, None)
    time.sleep(0.3)
    dash.ctx.store.drop_all()
    dash.qtbot.waitUntil(fut.done, timeout=20000)
    assert "event: state" in fut.result()


def test_a_stream_for_a_closed_dashboard_ends_without_a_state(dash):
    assert dash.login()[0] == 200
    dash.bridge.close()
    fut = _POOL.submit(_read_stream, dash, None)
    dash.qtbot.waitUntil(fut.done, timeout=20000)
    assert "event: state" not in fut.result()


def test_server_shutdown_cancels_open_streams(dash):
    assert dash.login()[0] == 200
    fut = _POOL.submit(_read_stream, dash, None)
    time.sleep(0.5)
    dash.close()                                           # the context ends the stream
    dash.qtbot.waitUntil(fut.done, timeout=20000)


# ------------------------------------------------------------ figures ---

def test_an_svg_figure_is_served_inside_a_sandbox(dash):
    figs = dash.plate / "out"
    figs.mkdir()
    (figs / "plot.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    assert dash.login()[0] == 200
    listing = dash.json("GET", f"/api/jobs/{dash.job.id}/figures")[1]
    fid = [f["id"] for f in listing if f["name"].endswith("plot.svg")][0]
    status, headers, _ = dash.req("GET", f"/api/jobs/{dash.job.id}/figures/{fid}")
    assert status == 200 and headers["Content-Security-Policy"] == "sandbox"
    assert headers["Content-Type"] == "image/svg+xml"


def test_a_log_that_does_not_exist_reads_as_empty(dash):
    dash.job.log_path = "/no/such/log.txt"
    assert dash.login()[0] == 200
    assert dash.json("GET", f"/api/jobs/{dash.job.id}/log")[1] == {"text": "", "next": 0}


# ------------------------------------------------- the screenshot door ---

def test_the_screenshot_door_needs_loopback_and_the_nonce_and_stays_on_this_site(dash):
    dash.ctx.screenshot_nonce = "s3cret-nonce"
    other = server.DashboardServer(dash.ctx, ["127.0.0.1"], None, port_range=None)
    port = other.start()
    try:
        dash.port, dash.origin = port, f"http://127.0.0.1:{port}"
        assert dash.req("GET", "/api/test-login?nonce=wrong", cookie=False)[0] == 404
        status, headers, _ = dash.req("GET", "/api/test-login?nonce=s3cret-nonce&to=/x", cookie=False)
        assert status == 302 and headers["Location"] == "/x"
        assert dash.last_cookies and "__Host-spacr_dash" in dash.last_cookies[0]
        status, headers, _ = dash.req("GET", "/api/test-login?nonce=s3cret-nonce&to=//evil.example",
                                      cookie=False)
        assert status == 302 and headers["Location"] == "/"
        status, headers, _ = dash.req("GET", "/api/test-login?nonce=s3cret-nonce&to=http://evil.example",
                                      cookie=False)
        assert headers["Location"] == "/"
    finally:
        other.stop()


# ------------------------------------------------------ the server itself ---

def _ctx(tmp_path):
    sess = session.new_session(tmp_path / "dash", machine="testbox")
    return server.DashboardContext(bridge=None, hub=EventHub(), session=sess, scheme="http")


def test_a_taken_port_is_reported_and_the_server_can_be_stopped_twice(tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen(1)
    try:
        srv = server.DashboardServer(_ctx(tmp_path), ["127.0.0.1"], None,
                                     port=taken.getsockname()[1])
        with pytest.raises(RuntimeError, match="could not start"):
            srv.start()
        srv.stop()
        srv.stop()
    finally:
        taken.close()


def test_the_first_free_port_of_the_range_is_used_and_every_address_shares_it(tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen(1)
    busy_port = taken.getsockname()[1]
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    free_port = probe.getsockname()[1]
    probe.close()
    try:
        ctx = _ctx(tmp_path)
        srv = server.DashboardServer(ctx, ["127.0.0.1", "127.0.0.2"], None,
                                     port_range=[busy_port, free_port])
        assert srv.start() == free_port == ctx.port
        for host in ("127.0.0.1", "127.0.0.2"):
            conn = http.client.HTTPConnection(host, free_port, timeout=10)
            conn.request("GET", "/healthz", headers={"Host": "127.0.0.1"})
            assert conn.getresponse().status == 200
            conn.close()
        srv.stop()
    finally:
        taken.close()


def test_a_port_the_system_chooses_is_shared_by_two_addresses(tmp_path):
    ctx = _ctx(tmp_path)
    srv = server.DashboardServer(ctx, ["127.0.0.1", "127.0.0.2"], None, port_range=None)
    port = srv.start()
    try:
        assert port and ctx.port == port
    finally:
        srv.stop()


def test_a_second_address_that_is_taken_gives_the_first_one_back(tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.2", 0))
    taken.listen(1)
    port = taken.getsockname()[1]
    try:
        srv = server.DashboardServer(_ctx(tmp_path), ["127.0.0.1", "127.0.0.2"], None, port=port)
        with pytest.raises(RuntimeError):
            srv.start()
        probe = socket.socket()
        probe.bind(("127.0.0.1", port))                    # the first address was released
        probe.close()
    finally:
        taken.close()


def test_stopping_a_server_whose_cleanup_fails_still_ends_its_thread(tmp_path):
    srv = server.DashboardServer(_ctx(tmp_path), ["127.0.0.1"], None, port_range=None)
    srv.start()
    srv._runner = None                                     # cleanup now raises; it is swallowed
    srv.stop()
    assert srv._thread is None
    server.DashboardServer(_ctx(tmp_path), ["127.0.0.1"], None).stop()   # never started


# ------------------------------------------------------------ service ---

def test_the_page_cannot_add_a_job_for_a_bad_folder(dash, tmp_path):
    assert dash.login()[0] == 200
    for body in ({"module": "mask", "folder": ""}, {"module": "mask", "folder": 7},
                 {"module": "mask", "folder": "a\u0000b"}, {"module": 3, "folder": "/x"}):
        assert dash.json("POST", "/api/jobs", body)[0] == 400
    missing = dash.plate / "not_made_yet"
    status, data = dash.json("POST", "/api/jobs", {"module": "mask", "folder": str(missing)})
    assert status == 400 and "not a folder" in data["error"]
    sub = dash.plate / "more"
    sub.mkdir()
    status, data = dash.json("POST", "/api/jobs", {"module": "mask", "folder": str(sub)})
    assert status == 200 and data["id"]


def test_the_allowed_folders_leave_out_blank_entries_the_root_and_repeats(make_controller, tmp_path):
    ctl = make_controller()
    job = _ready_job(ctl, tmp_path, "PlateA")
    ctx = service.ServiceContext(extra_roots=["", "   ", "/", "~", str(job.source), str(tmp_path)])
    roots = service.allowed_roots(ctl, ctx)
    assert roots.count(str(tmp_path.resolve())) == 1
    assert "/" not in roots and len(roots) == 2


def test_settings_edits_are_checked_before_they_reach_the_controller(dash):
    assert dash.login()[0] == 200
    url = f"/api/jobs/{dash.job.id}/settings"
    for values, want in (({}, 400), ({"a": 1, "b b": 2}, 400), ({"overrides": 1}, 403),
                         ({"k": [{"x": 1}]}, 400), ({"k": "x" * 5000}, 400),
                         ({"k": ["a"] * 1001}, 400), ({"path": "/etc/passwd"}, 403),
                         ({"paths": ["ok", "/etc/passwd"]}, 403)):
        assert dash.json("POST", url, {"values": values})[0] == want, values
    assert dash.json("POST", url, {"values": "not a mapping"})[0] == 400
    status, data = dash.json("GET", url)
    assert status == 200 and all(k not in data["values"] for k in service.FORBIDDEN_KEYS)


def test_the_settings_of_a_job_that_cannot_be_read_give_422(dash, monkeypatch):
    assert dash.login()[0] == 200

    def broken(job):
        raise ValueError("The settings file is damaged.\nsecond line")

    monkeypatch.setattr(bt, "resolve_job_settings", broken)
    status, data = dash.json("GET", f"/api/jobs/{dash.job.id}/settings")
    assert status == 422 and data["error"] == "The settings file is damaged."


def test_settings_show_paths_inside_the_job_folder_relative_to_it(dash, monkeypatch):
    assert dash.login()[0] == 200
    plate = str(dash.plate.resolve())
    real = bt.resolve_job_settings

    def with_paths(job):
        out = dict(real(job))
        out.update({"inside": plate + "/out", "same": plate, "elsewhere": "/etc/hosts", "plain": "x"})
        return out

    monkeypatch.setattr(bt, "resolve_job_settings", with_paths)
    values = dash.json("GET", f"/api/jobs/{dash.job.id}/settings")[1]["values"]
    assert values["inside"] == "./out" and values["same"] == "."
    assert values["elsewhere"] == "/etc/hosts" and values["plain"] == "x"


def test_a_job_that_is_not_ready_is_refused_clearly(dash, tmp_path):
    assert dash.login()[0] == 200
    bare = dash.ctl.add_folder(_plate(tmp_path, "Bare"), "mask")       # no settings yet
    for path, want in ((f"/api/jobs/{bare.id}/run", 409), (f"/api/jobs/{bare.id}/run-from", 409),
                       (f"/api/jobs/{bare.id}/rerun", 409), (f"/api/jobs/{bare.id}/stop", 409)):
        status, data = dash.json("POST", path)
        assert status == want and data["error"], path
    assert dash.json("POST", f"/api/jobs/{bare.id}/move", {"index": 10})[0] in (200, 409)


def test_run_from_starts_the_job_and_those_below_it(dash, tmp_path):
    assert dash.login()[0] == 200
    second = _ready_job(dash.ctl, tmp_path, "PlateB")
    status, data = dash.json("POST", f"/api/jobs/{dash.job.id}/run-from")
    assert status == 200 and data["count"] == 2
    dash.qtbot.waitUntil(lambda: second.status == bt.STATUS_SUCCESS, timeout=15000)


def test_a_running_job_cannot_be_removed_but_can_be_stopped_and_the_queue_paused(busy):
    status, data = busy.json("DELETE", f"/api/jobs/{busy.first.id}")
    assert status == 409 and "cannot be removed" in data["error"]
    assert busy.json("POST", f"/api/jobs/{busy.first.id}/run")[0] == 409        # already running
    assert busy.json("POST", f"/api/jobs/{busy.second.id}/run")[0] == 200       # waits its turn
    assert busy.json("POST", f"/api/jobs/{busy.second.id}/stop")[0] == 200      # leaves the list
    assert busy.json("POST", "/api/queue/pause")[0] == 200
    assert busy.json("POST", "/api/queue/pause")[0] == 409
    assert busy.json("POST", "/api/queue/resume")[0] == 200
    assert busy.json("POST", f"/api/jobs/{busy.first.id}/stop")[0] == 200


def test_a_job_cannot_move_ahead_of_the_job_it_waits_for(busy):
    busy.second.depends_on = [busy.first.id]
    status, data = busy.json("POST", f"/api/jobs/{busy.second.id}/move", {"index": 0})
    assert status == 409 and "cannot be moved" in data["error"]


def test_a_job_that_is_busy_cannot_be_edited_over_http(busy):
    status, data = busy.json("POST", f"/api/jobs/{busy.first.id}/settings",
                             {"values": {"nucleus_channel": "2"}})
    assert status == 422 and data["problems"]


# ------------------------------------------------------------ manager ---

def _manager(ctl, tmp_path, **kw):
    settings = kw.pop("settings", config.DashboardSettings(enabled=True))
    notes = []
    mgr = mgr_mod.DashboardManager(
        ctl, settings, root=tmp_path / "dashboard", notify=kw.pop("notify", notes.append),
        lan=kw.pop("lan", lambda: []), port_range=None, **kw)
    mgr.notes = notes
    return mgr


def test_the_default_notification_goes_to_the_channels_the_person_set_up(monkeypatch):
    from spacr import run_journal

    sent = []
    monkeypatch.setattr(run_journal, "_notification_config", lambda: None)
    monkeypatch.setattr(run_journal, "_dispatch_notification", lambda m, c: sent.append((m, c)))
    mgr_mod._default_notify({"title": "t"})
    assert sent == []                                       # no channel set up: nothing sent
    monkeypatch.setattr(run_journal, "_notification_config", lambda: {"channel": "x"})
    mgr_mod._default_notify({"title": "t"})
    assert sent == [({"title": "t"}, {"channel": "x"})]


def test_a_headless_run_also_prints_to_the_echo_and_a_second_job_stops_the_expiry_clock(
        make_controller, tmp_path):
    ctl = make_controller()
    echoed = []
    mgr = _manager(ctl, tmp_path, echo=echoed.append)
    ctl.running_changed.emit("")                            # idle before any run: nothing to do
    assert mgr.session is None and mgr.status()["running"] is False
    first = _ready_job(ctl, tmp_path, "PlateA")
    ctl.request_run(first.id)
    assert any("Run dashboard (alpha)" in line for line in echoed)
    assert mgr.session.expires                              # the run is over: the clock runs
    status = mgr.status()
    assert status["running"] and status["urls"] and status["username"] == mgr.session.username
    ctl.request_run(_ready_job(ctl, tmp_path, "PlateB").id)
    assert mgr.session.expires                              # restarted, then ended again
    assert any("stays up until" in line for line in echoed)
    mgr.shutdown_session()
    assert mgr.status() == {"running": False, "urls": [], "username": "", "expires": "", "mode": ""}
    mgr.shutdown_session()                                  # twice is harmless


def test_a_job_that_starts_while_one_runs_stops_the_expiry_clock(make_controller, qtbot, tmp_path):
    runner = Blocking()
    ctl = make_controller(threaded=True, runner=runner)
    mgr = _manager(ctl, tmp_path)
    try:
        ctl.request_run(_ready_job(ctl, tmp_path, "PlateA").id)
        qtbot.waitUntil(runner.started.is_set, timeout=15000)
        mgr.session.expires = "2999-01-01T00:00:00+00:00"
        ctl.running_changed.emit("another-job")
        assert mgr.session.expires == ""
        ctl.pause()
        ctl.running_changed.emit("")                        # paused: the queue is not over
        assert mgr.session.expires == ""
    finally:
        runner.release.set()
        qtbot.waitUntil(lambda: not ctl._running, timeout=15000)
        mgr.stop()


def test_without_a_certificate_backend_the_page_stays_on_this_computer(
        make_controller, tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "cryptography", None)
    monkeypatch.setattr(mgr_mod.tls.shutil, "which", lambda name: None)
    ctl = make_controller()
    mgr = _manager(ctl, tmp_path, lan=lambda: ["192.168.1.5"])
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    assert mgr.ctx.scheme == "http" and mgr.server.bind == ["127.0.0.1"]
    assert any("cannot make a certificate" in n for n in ctl.notices)
    mgr.stop()


def test_a_port_that_is_taken_is_said_and_leaves_nothing_behind(make_controller, tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen(1)
    try:
        ctl = make_controller()
        mgr = _manager(ctl, tmp_path, settings=config.DashboardSettings(
            enabled=True, port=taken.getsockname()[1]))
        ctl.request_run(_ready_job(ctl, tmp_path).id)
        assert mgr.server is None and mgr.session is None
        assert any("could not start" in n for n in ctl.notices)
        assert list((tmp_path / "dashboard").iterdir()) == []
    finally:
        taken.close()


def test_a_broken_notification_channel_does_not_stop_the_run(make_controller, tmp_path):
    def broken(message):
        raise OSError("mail server down")

    ctl = make_controller()
    mgr = _manager(ctl, tmp_path, notify=broken)
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    assert mgr.server is not None and job.status == bt.STATUS_SUCCESS
    assert any("notification was not sent: OSError" in n for n in ctl.notices)
    mgr.stop()


def test_a_tunnel_that_crashes_is_closed_and_said(make_controller, qtbot, tmp_path):
    stopped = []

    class Crashing:
        info = None

        def start(self, port):
            raise RuntimeError("boom")

        def stop(self):
            stopped.append(1)

    class Refusing:
        info = None

        def start(self, port):
            raise tunnel.TunnelError("Tailscale is not running.")

        def stop(self):
            stopped.append(2)

    for kind, word in ((Crashing, "The tunnel failed: RuntimeError"), (Refusing, "Tailscale is not running")):
        ctl = make_controller()
        mgr = _manager(ctl, tmp_path, settings=config.DashboardSettings(enabled=True, remote=True),
                       tunnel_factory=lambda k, kind=kind: kind(), verify=lambda u, n: True)
        ctl.request_run(_ready_job(ctl, tmp_path).id)
        qtbot.waitUntil(lambda: any(word in n for n in ctl.notices), timeout=5000)
        mgr.stop()
    assert 1 in stopped                                     # the crashed tunnel was closed


def test_a_tunnel_answer_after_the_session_ended_is_ignored(make_controller, tmp_path):
    ctl = make_controller()
    mgr = _manager(ctl, tmp_path)
    mgr._on_tunnel({"url": "https://late.trycloudflare.com"})
    assert mgr.urls == [] and mgr.session is None


def test_stopping_survives_a_tunnel_that_will_not_close(make_controller, tmp_path):
    class Stuck:
        info = None

        def stop(self):
            raise OSError("process gone")

    ctl = make_controller()
    mgr = _manager(ctl, tmp_path)
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    mgr.tunnel = Stuck()
    mgr.stop()
    assert mgr.tunnel is None and mgr.server is None
    mgr.stop()


def test_a_session_folder_deleted_from_outside_ends_the_dashboard(make_controller, tmp_path):
    import shutil

    ctl = make_controller()
    mgr = _manager(ctl, tmp_path)
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    shutil.rmtree(mgr.session.directory)
    mgr._check_expiry()
    assert mgr.server is None and mgr.session is None
    mgr._check_expiry()                                     # nothing left: nothing happens
