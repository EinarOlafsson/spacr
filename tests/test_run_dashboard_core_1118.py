"""Run dashboard (1118) step 2: the pure parts (no Qt, no network)."""
from __future__ import annotations

import asyncio
import os
import stat
import threading
from datetime import datetime, timedelta, timezone

import pytest

from spacr.run_dashboard import auth, config, events, netif, service, session


def test_dashboard_is_off_by_default_and_attach_returns_none():
    assert config.load_settings({}).enabled is False
    assert config.load_settings({}).remote is False
    from spacr import run_dashboard

    assert run_dashboard.attach(object(), config.load_settings({})) is None


def test_settings_read_and_clamp():
    s = config.load_settings({"dashboard/enabled": "true", "dashboard/port": "99999",
                              "dashboard/tunnel": "evil", "dashboard/allowed_roots": "/a:/b"})
    assert s.enabled and s.port == 0 and s.tunnel == "auto" and s.allowed_roots == ["/a", "/b"]


def test_password_hash_is_scrypt_and_verifies():
    pw = auth.new_password()
    assert len(pw) >= 24
    rec = auth.hash_password(pw)
    assert rec.startswith("scrypt$16384$8$1$") and pw not in rec
    assert auth.verify_password(pw, rec)
    assert not auth.verify_password(pw + "x", rec)
    assert not auth.verify_password(pw, "garbage")


def test_session_store_idle_and_absolute_expiry_and_rotation():
    now = [1000.0]
    store = auth.SessionStore(clock=lambda: now[0], idle=100, absolute=500)
    sid, csrf = store.create("1.2.3.4")
    assert store.get(sid)["csrf"] == csrf
    now[0] += 99
    assert store.get(sid) is not None            # touch
    now[0] += 101
    assert store.get(sid) is None                # idle
    sid2, _ = store.create("1.2.3.4")
    sid3, _ = store.create("1.2.3.4")
    assert sid2 != sid3                          # a new id every login
    for _ in range(6):
        now[0] += 90
        assert store.get(sid3) is not None or now[0] >= 1000 + 500
    assert store.get(sid3) is None               # absolute
    assert store.drop_all() >= 0


def test_session_deadline_caps_life():
    now = [0.0]
    store = auth.SessionStore(clock=lambda: now[0])
    sid, _ = store.create("ip", deadline=50)
    now[0] = 51
    assert store.get(sid) is None


def test_rate_limiter_lockout_and_global():
    now = [0.0]
    lim = auth.RateLimiter(clock=lambda: now[0])
    for _ in range(4):
        lim.record_failure("a")
    assert lim.retry_after("a") == 0
    lim.record_failure("a")
    assert lim.retry_after("a") > 0
    assert lim.retry_after("b") == 0
    now[0] += 901
    assert lim.retry_after("a") == 0
    for i in range(50):
        lim.record_failure(f"x{i}")
    assert lim.global_locked
    lim.reset()
    assert not lim.global_locked


def test_api_rate_bucket():
    now = [0.0]
    lim = auth.RateLimiter(clock=lambda: now[0], api_rate=3)
    assert [lim.allow_api("s") for _ in range(4)] == [True, True, True, False]
    now[0] += 1
    assert lim.allow_api("s")


def test_csrf_compare():
    assert auth.csrf_matches("abc", "abc")
    assert not auth.csrf_matches("abc", "abd") and not auth.csrf_matches("abc", None)
    assert not auth.csrf_matches("", "")


def test_netif_is_public():
    for ip in ("8.8.8.8", "1.1.1.1", "0.0.0.0", "::", "2001:4860:4860::8888", "junk"):
        assert netif.is_public(ip), ip
    for ip in ("127.0.0.1", "192.168.1.5", "10.0.0.2", "172.16.0.1", "100.64.3.4", "fd00::1", "::1"):
        assert not netif.is_public(ip), ip
    assert all(not netif.is_public(a) for a in netif.lan_addresses())
    assert "0.0.0.0" not in netif.lan_addresses()


def test_session_files_are_private_and_expire(tmp_path):
    root = tmp_path / "dash"
    s = session.new_session(root, machine="m1")
    s.password_hash = auth.hash_password("pw-secret-xyz")
    s.save()
    assert stat.S_IMODE(os.stat(s.directory).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(s.directory / "session.json").st_mode) == 0o600
    assert "pw-secret-xyz" not in (s.directory / "session.json").read_text()
    assert not s.is_expired()
    t0 = datetime.now(timezone.utc)
    s.mark_run_ended(t0)
    assert not s.is_expired(t0 + timedelta(hours=23))
    assert s.is_expired(t0 + timedelta(hours=25))
    s.mark_run_started()
    assert not s.is_expired(t0 + timedelta(hours=25))
    assert s.is_expired(t0 + timedelta(days=8))      # hard cap
    s.mark_run_ended(t0)
    s.save()
    assert session.purge_expired(root, t0 + timedelta(hours=1)) == []
    assert session.purge_expired(root, t0 + timedelta(hours=25)) == [s.session_id]
    assert not s.directory.exists()


def test_event_hub_since_and_wait():
    hub = events.EventHub(size=3)
    for i in range(5):
        hub.publish("k", i)
    assert [e["data"] for e in hub.since(0)] == [2, 3, 4]
    assert [e["seq"] for e in hub.since(4)] == [5]

    async def go():
        waiter = asyncio.create_task(hub.wait(5, 5))
        await asyncio.sleep(0.05)
        threading.Thread(target=hub.publish, args=("k", "late")).start()
        return await waiter

    assert asyncio.run(go())[0]["data"] == "late"
    assert asyncio.run(hub.wait(99, 0.05)) == []


def test_service_validators():
    ok = service.validate_args("move", {"id": "mask-1", "index": 2})
    assert ok == {"id": "mask-1", "index": 2}
    for bad in ({"id": "../x", "index": 1}, {"id": "a", "index": -1}, {"id": "a", "index": True},
                {"id": "a b", "index": 1}):
        with pytest.raises(service.ServiceError):
            service.validate_args("move", bad)
    with pytest.raises(service.ServiceError) as err:
        service.validate_args("shell", {})
    assert err.value.status == 404
    with pytest.raises(service.ServiceError):
        service.validate_args("edit_settings", {"id": "a", "values": {"overrides": "x=1"}})
    with pytest.raises(service.ServiceError):
        service.validate_args("edit_settings", {"id": "a", "values": {"k": {"nested": 1}}})
    assert service.validate_args("edit_settings", {"id": "a", "values": {"k": [1, "b"]}})
    with pytest.raises(service.ServiceError):
        service.validate_args("add_job", {"module": "not_a_module", "folder": "/x"})


def test_path_allowed_blocks_traversal_and_symlinks(tmp_path):
    root = tmp_path / "plate"
    root.mkdir()
    (tmp_path / "secret").mkdir()
    (root / "link").symlink_to(tmp_path / "secret")
    roots = [str(root.resolve())]
    assert service.path_allowed(str(root / "sub"), roots)
    assert not service.path_allowed(str(root / ".." / "secret"), roots)
    assert not service.path_allowed(str(root / "link"), roots)
    assert not service.path_allowed("/etc/passwd", roots)
    assert not service.path_allowed(str(tmp_path / "plate2"), roots)   # prefix lookalike


def test_figures_listing_limits_and_containment(tmp_path, monkeypatch):
    import time
    from spacr.run_dashboard import figures

    root = tmp_path / "plate"
    (root / "out").mkdir(parents=True)
    (root / ".hidden").mkdir()
    for name in ("a.png", "b.jpg", "c.svg", "d.pdf", "e.txt", ".hidden/x.png"):
        (root / "out" / name if "/" not in name else root / name).write_bytes(b"x" * 10)
    old = root / "out" / "old.png"
    old.write_bytes(b"x")
    os.utime(old, (1, 1))
    monkeypatch.setattr(figures, "MAX_BYTES", 5)
    (root / "out" / "small.png").write_bytes(b"x" * 3)
    reg = figures.FigureRegistry()
    started = datetime.fromtimestamp(time.time() - 1000, timezone.utc).isoformat()
    got = figures.list_for({"id": "j", "source": str(root), "started": started}, reg)
    assert [f["name"] for f in got] == ["out/small.png"]    # others: too big / old / hidden / wrong type
    monkeypatch.setattr(figures, "MAX_BYTES", 10 ** 6)
    monkeypatch.setattr(figures, "MAX_FILES", 2)
    got = figures.list_for({"id": "j", "source": str(root), "started": started}, reg)
    assert len(got) == 2 and all(len(f["id"]) == 16 for f in got)
    assert figures.list_for({"id": "j", "source": "", "started": ""}, reg) == []
    assert reg.resolve("j", got[0]["id"]) and reg.resolve("other", got[0]["id"]) is None
