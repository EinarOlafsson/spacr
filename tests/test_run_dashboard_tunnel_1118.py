"""Run dashboard (1118) step 8: tunnel handling with the programs mocked (no real tunnel)."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from spacr.run_dashboard import tunnel


def test_nothing_installed_gives_the_install_message():
    mgr = tunnel.TunnelManager(which=lambda name: None)
    assert mgr.detect() is None
    with pytest.raises(tunnel.TunnelError) as err:
        mgr.start(8765)
    assert "Install Tailscale" in str(err.value) and "cloudflared" in str(err.value)
    assert mgr.info is None


def test_tailscale_funnel_is_started_and_stopped():
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if cmd[1] == "status":
            return SimpleNamespace(returncode=0, stdout=json.dumps(
                {"BackendState": "Running", "Self": {"DNSName": "box.tail1234.ts.net."}}))
        return SimpleNamespace(returncode=0, stdout="")

    mgr = tunnel.TunnelManager(which=lambda n: "/usr/bin/tailscale" if n == "tailscale" else None, run=run)
    assert mgr.start(8800) == "https://box.tail1234.ts.net"
    assert any("--bg" in c and "http://127.0.0.1:8800" in c for c in calls)
    assert mgr.info == {"kind": "tailscale", "pid": 0}
    mgr.stop()
    assert calls[-1][-2:] == ["--https=443", "off"] and mgr.info is None


def test_tailscale_not_running_falls_back_to_cloudflared_in_auto():
    def run(cmd, **kw):
        return SimpleNamespace(returncode=0, stdout=json.dumps({"BackendState": "Stopped"}))

    started = []

    class Proc:
        pid = 4242
        stderr = iter(["boring\n", "INF https://quiet-fox-1.trycloudflare.com ok\n"])

    def popen(cmd, **kw):
        started.append(cmd)
        return Proc()

    killed = []
    mgr = tunnel.TunnelManager(which=lambda n: f"/bin/{n}", run=run, popen=popen, kill=killed.append)
    assert mgr.start(8801) == "https://quiet-fox-1.trycloudflare.com"
    assert started[0][1:] == ["tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8801"]
    assert mgr.info == {"kind": "cloudflared", "pid": 4242}
    mgr.stop()
    assert killed == [4242]


def test_cloudflared_without_url_times_out_and_is_stopped():
    class Proc:
        pid = 7
        stderr = iter([])

    killed = []
    mgr = tunnel.TunnelManager(kind="cloudflared", which=lambda n: "/bin/cloudflared",
                               popen=lambda cmd, **kw: Proc(), kill=killed.append, timeout=0.2)
    with pytest.raises(tunnel.TunnelError):
        mgr.start(1)
    assert killed == [7]


def test_public_url_must_be_https_and_return_the_nonce():
    assert not tunnel.verify_public_url("http://x.example", "n", fetch=lambda u: b'{"nonce":"n"}')
    assert tunnel.verify_public_url("https://x.example", "n", fetch=lambda u: b'{"nonce":"n"}')
    assert not tunnel.verify_public_url("https://x.example", "n", fetch=lambda u: b'{"nonce":"z"}',
                                        timeout=0, sleep=lambda s: None)

    def boom(u):
        raise OSError("tls")

    assert not tunnel.verify_public_url("https://x.example", "n", fetch=boom, timeout=0)
