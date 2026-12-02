"""Run dashboard (1118) step 7: the manager (life cycle, notification, tunnel, expiry)."""
from __future__ import annotations

import http.client
import json
import ssl
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from spacr.run_dashboard import config, manager as mgr_mod, session, tunnel
from tests.qt.test_job_queue_1116 import (  # noqa: F401
    FakeRunner, _plate, _ready_job, _spacr_home, make_controller)


def _manager(ctl, tmp_path, **kw):
    settings = kw.pop("settings", config.DashboardSettings(enabled=True))
    notes = []
    mgr = mgr_mod.DashboardManager(
        ctl, settings, root=tmp_path / "dashboard", notify=notes.append,
        lan=kw.pop("lan", lambda: []), port_range=None, **kw)
    mgr.notes = notes
    return mgr


def _https_get(port, path):
    conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10,
                                       context=ssl._create_unverified_context())
    conn.request("GET", path)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def _in_thread(qtbot, fn, *args):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("v", fn(*args)), daemon=True)
    t.start()
    qtbot.waitUntil(lambda: "v" in out, timeout=15000)
    return out["v"]


def test_starts_with_first_job_serves_https_and_expires_24h_after(make_controller, qtbot, tmp_path):
    ctl = make_controller()
    mgr = _manager(ctl, tmp_path)
    assert mgr.server is None                              # nothing before a run
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)                                # synchronous fake run
    assert mgr.server is not None and mgr.session.expires
    st, data = _in_thread(qtbot, _https_get, mgr.server.port, "/healthz")
    assert st == 200 and json.loads(data)["nonce"] == mgr.session.nonce
    assert mgr.session.password_hash.startswith("scrypt$") and mgr.password
    said = " ".join(ctl.notices)
    assert mgr.session.username in said and mgr.password in said     # shown once, in the console
    assert "Certificate SHA-256" in said
    # 23 h later: still there; 25 h later: gone
    sess_dir = mgr.session.directory
    mgr.session.expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    mgr._check_expiry()
    assert mgr.server is not None and sess_dir.exists()
    mgr.session.expires = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    server_obj = mgr.server
    mgr._check_expiry()
    assert mgr.server is None and not sess_dir.exists() and server_obj._thread is None


def test_expired_dashboard_purged_at_next_start(make_controller, tmp_path):
    ctl = make_controller()
    old = session.new_session(tmp_path / "dashboard")
    old.mark_run_ended(datetime.now(timezone.utc) - timedelta(hours=30))
    old.save()
    mgr = _manager(ctl, tmp_path)
    assert not old.directory.exists() and mgr.server is None


def test_notification_body_has_no_password(make_controller, tmp_path):
    ctl = make_controller()
    mgr = _manager(ctl, tmp_path)
    job = _ready_job(ctl, tmp_path)
    ctl.request_run(job.id)
    assert len(mgr.notes) == 1
    message = mgr.notes[0]
    assert mgr.password and mgr.password not in json.dumps(message)
    assert mgr.session.username in message["body"] and message["failed"] is False
    mgr.stop()


def test_off_means_nothing_listens(make_controller, tmp_path):
    from spacr import run_dashboard

    ctl = make_controller()
    assert run_dashboard.attach(ctl, config.DashboardSettings()) is None


def test_attach_when_enabled_returns_a_manager(make_controller, tmp_path, monkeypatch):
    from spacr import run_dashboard

    monkeypatch.setenv("SPACR_DASHBOARD_HOME", str(tmp_path / "dash"))
    ctl = make_controller()
    mgr = run_dashboard.attach(ctl, config.DashboardSettings(enabled=True))
    assert mgr is not None and mgr.server is None
    mgr.stop()


def test_tunnel_missing_prints_install_message_and_stays_loopback(make_controller, qtbot, tmp_path):
    ctl = make_controller()
    mgr = _manager(ctl, tmp_path, settings=config.DashboardSettings(enabled=True, remote=True),
                   tunnel_factory=lambda kind: tunnel.TunnelManager(which=lambda n: None))
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    qtbot.waitUntil(lambda: any("Install Tailscale" in n for n in ctl.notices), timeout=5000)
    assert mgr.server.bind == ["127.0.0.1"] and mgr.ctx.scheme == "http"
    assert mgr.session.public_url == "" and mgr.notes == []        # nothing announced publicly
    mgr.stop()


def test_remote_mode_binds_loopback_only_and_allows_the_public_host(make_controller, qtbot, tmp_path):
    ctl = make_controller()

    class FakeTunnel:
        info = {"kind": "cloudflared", "pid": 99}
        stopped = False

        def start(self, port):
            self.port = port
            return "https://quiet-fox.trycloudflare.com"

        def stop(self):
            FakeTunnel.stopped = True

    verified = []
    mgr = _manager(ctl, tmp_path, settings=config.DashboardSettings(enabled=True, remote=True),
                   tunnel_factory=lambda kind: FakeTunnel(),
                   verify=lambda url, nonce: verified.append((url, nonce)) or True,
                   lan=lambda: ["192.168.1.5"])           # a LAN address must NOT be bound in remote mode
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    qtbot.waitUntil(lambda: bool(mgr.session.public_url), timeout=5000)
    assert mgr.server.bind == ["127.0.0.1"]
    assert verified == [("https://quiet-fox.trycloudflare.com", mgr.session.nonce)]
    assert "quiet-fox.trycloudflare.com" in mgr.ctx.hosts
    assert "https://quiet-fox.trycloudflare.com" in mgr.ctx.origins()
    assert any("PUBLIC" in n for n in ctl.notices)
    assert mgr.notes and "trycloudflare" in mgr.notes[0]["body"] and mgr.password not in mgr.notes[0]["body"]
    assert mgr.session.tunnel == {"kind": "cloudflared", "pid": 99}
    mgr.shutdown_session()
    assert FakeTunnel.stopped and mgr.server is None


def test_failed_public_check_closes_the_tunnel(make_controller, qtbot, tmp_path):
    ctl = make_controller()
    stopped = []

    class FakeTunnel:
        info = None

        def start(self, port):
            return "https://x.trycloudflare.com"

        def stop(self):
            stopped.append(1)

    mgr = _manager(ctl, tmp_path, settings=config.DashboardSettings(enabled=True, remote=True),
                   tunnel_factory=lambda kind: FakeTunnel(), verify=lambda u, n: False)
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    qtbot.waitUntil(lambda: any("verified HTTPS" in n for n in ctl.notices), timeout=5000)
    assert stopped and mgr.session.public_url == ""
    mgr.stop()


def test_revoke_changes_the_password(make_controller, tmp_path):
    ctl = make_controller()
    mgr = _manager(ctl, tmp_path)
    assert mgr.revoke() is None
    ctl.request_run(_ready_job(ctl, tmp_path).id)
    first = mgr.password
    new = mgr.revoke()
    assert new and new != first
    from spacr.run_dashboard import auth
    assert auth.verify_password(new, mgr.session.password_hash)
    mgr.stop()
