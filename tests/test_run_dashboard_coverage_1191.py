"""Run dashboard (1191): the parts that need no Qt, driven for real.

Real certificates are made in tmp_path, real files are written and read, and
the one process started (a stand-in named cloudflared) is a real child that
the session purge really ends.
"""
from __future__ import annotations

import os
import socket
import ssl
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

from spacr.run_dashboard import config, figures, netif, session, tls


# ---------------------------------------------------------------- tls ---

def test_openssl_makes_a_certificate_that_loads_when_cryptography_is_missing(
        tmp_path, monkeypatch):
    import shutil

    if not shutil.which("openssl"):
        pytest.skip("no openssl program")
    monkeypatch.setitem(sys.modules, "cryptography", None)
    made = tls.ensure_self_signed(tmp_path / "s", ["box", "box", "", "10.1.2.3", "localhost"])
    assert made is not None
    cert, key, fp = made
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    assert len(fp.split(":")) == 32
    assert oct(os.stat(key).st_mode & 0o777) == "0o600"


def test_no_certificate_backend_means_none(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cryptography", None)
    monkeypatch.setattr(tls.shutil, "which", lambda name: None)
    assert tls.ensure_self_signed(tmp_path / "s", ["box"]) is None


def test_a_failing_openssl_is_reported_as_no_certificate(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cryptography", None)
    fake = tmp_path / "openssl"
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setattr(tls.shutil, "which", lambda name: str(fake))
    assert tls.ensure_self_signed(tmp_path / "s", []) is None


def test_the_cryptography_certificate_names_every_host_once(tmp_path):
    made = tls.ensure_self_signed(tmp_path / "c", ["a", "a", "", "127.0.0.1", "fe80::1%eth0"])
    if made is None:
        pytest.skip("no certificate backend")
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(made[0].read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert sorted(san.get_values_for_type(x509.DNSName)) == ["a", "localhost"]
    assert len(san.get_values_for_type(x509.IPAddress)) == 2


# ------------------------------------------------------------ session ---

def test_parse_iso_reads_naive_as_utc_and_rejects_junk():
    assert session.parse_iso("2026-01-01T00:00:00").tzinfo == timezone.utc
    assert session.parse_iso("not a time") is None
    assert session.parse_iso("") is None


def test_a_session_folder_without_a_readable_record_loads_as_none(tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    assert session.DashboardSession.load(folder) is None
    (folder / "session.json").write_text("{broken")
    assert session.DashboardSession.load(folder) is None
    (folder / "session.json").write_text('[1, 2]')       # a list: this once raised AttributeError
    assert session.DashboardSession.load(folder) is None
    (folder / "session.json").write_text('{"session_id": "a"}')       # fields missing
    assert session.DashboardSession.load(folder) is None


def test_purge_ignores_a_missing_root_and_plain_files(tmp_path):
    assert session.purge_expired(tmp_path / "nowhere") == []
    root = tmp_path / "root"
    root.mkdir()
    (root / "stray.txt").write_text("x")
    assert session.purge_expired(root) == []
    assert (root / "stray.txt").exists()


def test_purge_removes_old_unreadable_folders_and_keeps_young_ones(tmp_path):
    root = tmp_path / "root"
    young, old = root / "young", root / "old"
    young.mkdir(parents=True)
    old.mkdir()
    long_ago = time.time() - 7200
    os.utime(old, (long_ago, long_ago))
    assert session.purge_expired(root) == ["old"]
    assert young.exists() and not old.exists()


def test_purge_ends_a_recorded_cloudflared_but_not_another_program(tmp_path):
    root = tmp_path / "root"
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "cloudflared"])
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        mine = session.new_session(root, machine="m")
        mine.tunnel = {"kind": "cloudflared", "pid": victim.pid}
        mine.expires = "2000-01-01T00:00:00+00:00"
        mine.save()
        other = session.new_session(root, machine="m")
        other.tunnel = {"kind": "cloudflared", "pid": bystander.pid}
        other.expires = "2000-01-01T00:00:00+00:00"
        other.save()
        assert sorted(session.purge_expired(root)) == sorted([mine.session_id, other.session_id])
        assert victim.wait(10) != 0                       # ended by the signal
        assert bystander.poll() is None                   # its pid is not a cloudflared
    finally:
        for proc in (victim, bystander):
            proc.kill()
            proc.wait()


def test_a_pid_that_is_gone_or_not_a_number_is_left_alone(monkeypatch):
    assert [session._kill_cloudflared(p) for p in ("x", None, 2 ** 22 + 12345)] == [None] * 3
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "cloudflared"])
    try:
        def refuse(pid, sig):
            raise PermissionError

        with monkeypatch.context() as patch:
            patch.setattr(session.os, "kill", refuse)
            assert session._kill_cloudflared(proc.pid) is None   # the refusal is swallowed
        assert proc.poll() is None                        # and the process was left alone
    finally:
        proc.kill()
        proc.wait()


# ------------------------------------------------------------- netif ---

def test_lan_addresses_survive_a_failing_network_and_list_each_address_once(monkeypatch):
    def lookup(name, port):
        return [(0, 0, 0, "", ("192.168.7.7", 0)), (0, 0, 0, "", ("192.168.7.7", 0)),
                (0, 0, 0, "", ("8.8.8.8", 0)), (0, 0, 0, "", ("not-an-ip", 0))]

    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def connect(self, target):
            pass

        def getsockname(self):
            return ("192.168.7.7", 5)

    monkeypatch.setattr(netif.socket, "getaddrinfo", lookup)
    monkeypatch.setattr(netif.socket, "socket", lambda *a, **k: Probe())
    assert netif.lan_addresses() == ["192.168.7.7"]

    def down(*a, **k):
        raise OSError("network is down")

    monkeypatch.setattr(netif.socket, "getaddrinfo", down)
    monkeypatch.setattr(netif.socket, "socket", down)
    assert netif.lan_addresses() == []


def test_loopback_and_unreadable_addresses():
    assert netif.is_loopback("127.0.0.5") and netif.is_loopback("::1")
    assert not netif.is_loopback("10.0.0.1") and not netif.is_loopback("junk")


# ------------------------------------------------------------ config ---

def test_state_root_follows_the_environment_and_otherwise_the_spacr_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPACR_DASHBOARD_HOME", str(tmp_path / "chosen"))
    assert config.state_root() == tmp_path / "chosen"
    monkeypatch.delenv("SPACR_DASHBOARD_HOME")
    monkeypatch.setenv("SPACR_HOME", str(tmp_path / "home"))
    assert config.state_root() == tmp_path / "home" / "dashboard"


def test_settings_read_from_a_store_and_survive_a_broken_store(monkeypatch):
    class Store:
        def __init__(self, data):
            self.data = data

        def value(self, key, default=None):
            if self.data == "broken":
                raise RuntimeError("unreadable")
            return self.data.get(key, default)

    data = {"dashboard/enabled": "yes", "dashboard/remote": 1, "dashboard/port": "8800",
            "dashboard/tunnel": "tailscale", "dashboard/allowed_roots": f"/a{os.pathsep} {os.pathsep}/b"}
    monkeypatch.setattr(config, "_store", lambda: Store(data))
    got = config.load_settings()
    assert (got.enabled, got.remote, got.port, got.tunnel) == (True, True, 8800, "tailscale")
    assert got.allowed_roots == ["/a", "/b"]
    monkeypatch.setattr(config, "_store", lambda: Store("broken"))
    assert config.load_settings() == config.DashboardSettings()
    monkeypatch.setattr(config, "_store", lambda: None)
    assert config.load_settings() == config.DashboardSettings()


def test_a_port_that_is_not_a_number_or_out_of_range_means_pick_one():
    assert config.load_settings({"dashboard/port": "eighty"}).port == 0
    assert config.load_settings({"dashboard/port": None}).port == 0
    assert config.load_settings({"dashboard/port": -3}).port == 0
    assert config.load_settings({"dashboard/enabled": None}).enabled is False
    assert config.load_settings({"dashboard/enabled": True}).enabled is True


def test_the_store_is_none_without_qt(monkeypatch):
    import builtins

    real = builtins.__import__

    def refuse(name, *a, **k):
        if name.endswith("preferences"):
            raise ImportError("no Qt")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", refuse)
    assert config._store() is None


# ----------------------------------------------------------- figures ---

def test_a_figure_that_changed_after_listing_is_no_longer_served(tmp_path, monkeypatch):
    root = tmp_path / "plate"
    root.mkdir()
    real = os.path.realpath(root)
    pic = root / "a.png"
    pic.write_bytes(b"png")
    reg = figures.FigureRegistry()
    fid = reg.add("j", os.path.realpath(pic), real)
    assert reg.resolve("j", fid) == (os.path.realpath(pic), "image/png")
    # replaced by a symlink to a file elsewhere
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"s")
    pic.unlink()
    pic.symlink_to(outside)
    assert reg.resolve("j", fid) is None
    pic.unlink()
    assert reg.resolve("j", fid) is None                  # gone
    # registered under a root it does not lie in
    out = reg.add("j", os.path.realpath(outside), real)
    assert reg.resolve("j", out) is None
    # grew past the size limit
    pic.write_bytes(b"x" * 20)
    big = reg.add("j", os.path.realpath(pic), real)
    monkeypatch.setattr(figures, "MAX_BYTES", 5)
    assert reg.resolve("j", big) is None
    monkeypatch.setattr(figures, "MAX_BYTES", 10 ** 6)
    # an extension that is not a figure type
    txt = root / "a.txt"
    txt.write_text("t")
    assert reg.resolve("j", reg.add("j", os.path.realpath(txt), real)) is None


def test_the_listing_skips_files_it_cannot_stat_or_that_resolve_outside(tmp_path, monkeypatch):
    root = tmp_path / "plate"
    root.mkdir()
    (root / "a.png").write_bytes(b"x")
    (root / "b.png").write_bytes(b"x")
    (root / "link.png").symlink_to(root / "a.png")
    real_stat = os.stat
    real_path = os.path.realpath

    def stat(path, *a, **k):
        if str(path).endswith("a.png"):
            raise OSError("vanished")
        return real_stat(path, *a, **k)

    monkeypatch.setattr(figures.os, "stat", stat)
    got = figures.list_for({"id": "j", "source": str(root), "started": ""}, figures.FigureRegistry())
    assert [f["name"] for f in got] == ["b.png"]
    monkeypatch.setattr(figures.os, "stat", real_stat)

    def moved(path, *a, **k):
        return "/elsewhere/b.png" if str(path).endswith("b.png") else real_path(path, *a, **k)

    monkeypatch.setattr(figures.os.path, "realpath", moved)
    got = figures.list_for({"id": "j", "source": str(root), "started": ""}, figures.FigureRegistry())
    assert [f["name"] for f in got] == ["a.png"]


# ------------------------------------------------------------ tunnel ---

def _tailscale(status, funnel_rc=0):
    from types import SimpleNamespace

    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if cmd[1] == "status":
            return SimpleNamespace(returncode=0, stdout=status)
        return SimpleNamespace(returncode=funnel_rc, stdout="")

    return run, calls


def test_tailscale_problems_are_explained_and_a_forced_tailscale_does_not_fall_back():
    import json
    from spacr.run_dashboard import tunnel

    which = lambda n: f"/bin/{n}"                                   # noqa: E731
    for status, run_rc, words in (
            ("this is not json", 0, "not running"),
            (json.dumps({"BackendState": "Running", "Self": {}}), 0, "no machine name"),
            (json.dumps({"BackendState": "Running", "Self": {"DNSName": "b.ts.net."}}), 1,
             "Funnel did not start")):
        run, _calls = _tailscale(status, run_rc)
        mgr = tunnel.TunnelManager(kind="tailscale", which=which, run=run)
        with pytest.raises(tunnel.TunnelError, match=words):
            mgr.start(9)
        assert mgr.info is None


def test_a_tailscale_that_cannot_be_closed_and_a_kill_that_fails_do_not_stop_the_close():
    import json
    from spacr.run_dashboard import tunnel

    good = json.dumps({"BackendState": "Running", "Self": {"DNSName": "b.ts.net."}})
    run, _ = _tailscale(good)
    mgr = tunnel.TunnelManager(kind="tailscale", which=lambda n: "/bin/tailscale", run=run)
    assert mgr.start(9) == "https://b.ts.net"

    def broken(cmd, **kw):
        raise OSError("daemon gone")

    mgr._run = broken
    mgr.stop()
    assert mgr.info is None and mgr.url == ""

    class Proc:
        pid = 5
        stderr = iter(["INF https://a-b.trycloudflare.com\n"])

    def bad_kill(pid):
        raise OSError("no")

    cf = tunnel.TunnelManager(kind="cloudflared", which=lambda n: "/bin/cloudflared",
                              popen=lambda cmd, **kw: Proc(), kill=bad_kill)
    assert cf.start(9).endswith("trycloudflare.com")
    cf.stop()
    assert cf.info is None


def test_the_public_address_check_retries_until_the_name_answers():
    from spacr.run_dashboard import tunnel

    answers = [OSError("not yet"), b"{broken", b'{"nonce": "n"}']
    pauses = []

    def fetch(url):
        item = answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    assert tunnel.verify_public_url("https://x.example/", "n", fetch=fetch,
                                    timeout=60, sleep=pauses.append)
    assert pauses == [2.0, 2.0]


def test_the_default_check_gives_up_on_an_address_that_does_not_answer():
    from spacr.run_dashboard import tunnel

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                           # nothing listens here now
    assert not tunnel.verify_public_url(f"https://127.0.0.1:{port}", "n", timeout=0)


def test_the_default_check_reads_a_real_https_answer_when_the_certificate_is_trusted(
        tmp_path, monkeypatch):
    import http.server
    import json
    import threading
    import urllib.request
    from spacr.run_dashboard import tunnel

    made = tls.ensure_self_signed(tmp_path / "c", ["localhost", "127.0.0.1"])
    if made is None:
        pytest.skip("no certificate backend")
    cert, key, _fp = made

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"nonce": "abc"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    sctx.load_cert_chain(cert, key)
    httpd.socket = sctx.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    # trust exactly this certificate, the way a public certificate would be trusted
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setattr(urllib.request, "_opener", None)    # urlopen keeps its first TLS context
    try:
        assert tunnel.verify_public_url(f"https://localhost:{httpd.server_port}", "abc", timeout=5)
        assert not tunnel.verify_public_url(f"https://localhost:{httpd.server_port}", "zzz",
                                            timeout=0)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_killpg_ends_only_a_cloudflared_process_group():
    from spacr.run_dashboard import tunnel

    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "cloudflared"],
                              start_new_session=True)
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
    try:
        tunnel._killpg(bystander.pid)
        tunnel._killpg(2 ** 22 + 777)                   # no such process: nothing happens
        assert bystander.poll() is None
        tunnel._killpg(victim.pid)
        assert victim.wait(10) != 0
    finally:
        bystander.kill()
        bystander.wait()
        victim.kill()
        victim.wait()
