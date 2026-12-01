"""Screenshots of the run dashboard (item 1118, evidence only).

Starts a Job queue controller with a fake runner and four jobs (done, failed,
running at step 3 of 10, waiting), serves the dashboard on 127.0.0.1 over
HTTPS (self-signed), and drives headless Chrome at phone and desktop sizes.
Nothing real runs, nothing leaves this computer, nothing is written under
/nas_mnt. Usage: python scripts/dashboard_screenshots.py OUT_DIR
"""
from __future__ import annotations

import asyncio
import os
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["SPACR_DASHBOARD_SCREENSHOT"] = "1"

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from spacr import batch as bt
from spacr.qt.job_queue import JobQueueController
from spacr.run_dashboard import auth, server, session, tls
from spacr.run_dashboard.events import EventHub
from spacr.run_dashboard.qt_bridge import QueueBridge

CHROME = "/usr/bin/google-chrome"
PASSWORD = "screenshot-password-not-secret"


def plate(root: Path, name: str) -> Path:
    """A tiny plate folder the validator accepts."""
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    for well in ("0001", "0002"):
        for channel in (1, 2, 3):
            tifffile.imwrite(folder / f"W{well}F0001T0001Z000C{channel}.tif", np.zeros((16, 16), np.uint16))
    return folder


def figure(path: Path, title: str, seed: int) -> None:
    """A small synthetic figure."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (640, 420), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 14), title, fill="black")
    xs = np.linspace(40, 600, 24)
    ys = 340 - np.cumsum(rng.random(24)) * 10
    for a, b in zip(zip(xs[:-1], ys[:-1]), zip(xs[1:], ys[1:])):
        draw.line([a, b], fill=(10, 99, 196), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main(out: str) -> int:
    """Build the scene and take every shot."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="dash1118_"))
    os.environ["SPACR_HOME"] = str(work / "home")
    bt._template_job_folder = lambda: str(work / "jobs")
    app = QApplication.instance() or QApplication([])
    release = threading.Event()

    def runner(job, settings_path, log_path):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(
            "Loading images from plate P3\nMask generation: cellpose cpsam_v2\n"
            "Progress: 1/10\nProgress: 2/10\nProgress: 3/10\nfield 3 done, 1 object per field\n",
            encoding="utf-8")
        release.wait(120)
        return 0

    ctl = JobQueueController(threaded=True, runner=runner)
    jobs = []
    for n in range(1, 5):
        job = ctl.add_folder(plate(work, f"P{n}"), "mask")
        bt._save_job_settings(job, {"nucleus_channel": 0, "metadata_type": "cq1"})
        jobs.append(job)
    done, failed, running, waiting = jobs
    done.status, done.started, done.finished = bt.STATUS_SUCCESS, "2026-12-01T08:00:00+00:00", "2026-12-01T08:12:30+00:00"
    failed.status, failed.error = bt.STATUS_FAILED, "ValueError: channel 3 is not in the metadata"
    failed.started, failed.finished = "2026-12-01T08:13:00+00:00", "2026-12-01T08:13:20+00:00"
    ctl.request_run(running.id)
    ctl.request_run(waiting.id)
    deadline = time.time() + 20
    while ctl.running_id() != running.id and time.time() < deadline:
        app.processEvents()
        time.sleep(0.05)
    while not running.started and time.time() < deadline:   # figures must be newer than the start
        app.processEvents()
        time.sleep(0.05)
    time.sleep(1.2)
    for n, name in enumerate(("nuclei_per_well.png", "pathogen_area.png")):
        figure(Path(running.source) / "results" / name, name, n)
    time.sleep(1.5)   # let poll_log read the phase

    hub = EventHub()
    bridge = QueueBridge(ctl, hub)
    sess = session.new_session(work / "dash", machine="WS-microscope-2")
    sess.password_hash = auth.hash_password(PASSWORD)
    sess.save()
    made = tls.ensure_self_signed(sess.directory, ["WS-microscope-2", "127.0.0.1"])
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(made[0], made[1])
    nonce = "shotnonce" + os.urandom(4).hex()
    ctx = server.DashboardContext(bridge=bridge, hub=hub, session=sess, scheme="https", mode="local",
                                  screenshot_nonce=nonce, version="alpha")
    srv = server.DashboardServer(ctx, ["127.0.0.1"], context, port_range=None)
    port = srv.start()
    bridge.publish_now()
    profile = work / "chrome"
    shots = []

    def sel(tab):
        return f"/?tab={tab}&job={running.id}"

    # (name, width, height, path, signed in, theme)
    plan = [("phone_login", 390, 844, "/login", False, "dark"),
            ("phone_jobs", 390, 844, sel("jobs"), True, "dark"),
            ("phone_console", 390, 844, sel("console"), True, "dark"),
            ("phone_figures", 390, 844, sel("figures"), True, "dark"),
            ("phone_new", 390, 844, sel("new"), True, "dark"),
            ("phone_jobs_light", 390, 844, sel("jobs"), True, "light"),
            ("desktop_login", 1440, 900, "/login", False, "dark"),
            ("desktop_dashboard", 1440, 900, sel("jobs"), True, "dark"),
            ("desktop_dashboard_light", 1440, 900, sel("jobs"), True, "light"),
            ("phone_jobs_public_badge", 390, 844, sel("jobs"), True, "dark")]
    done_flag = {}

    async def drive():
        import base64
        import aiohttp

        base = f"https://127.0.0.1:{port}"
        debug = 9333 + os.getpid() % 500
        proc = subprocess.Popen(
            [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--ignore-certificate-errors",
             f"--remote-debugging-port={debug}", f"--user-data-dir={profile}", "--hide-scrollbars",
             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            async with aiohttp.ClientSession() as http:
                target = None
                for _ in range(100):
                    try:
                        async with http.get(f"http://127.0.0.1:{debug}/json/list") as resp:
                            pages = [t for t in await resp.json() if t.get("type") == "page"]
                        if pages:
                            target = pages[0]["webSocketDebuggerUrl"]
                            break
                    except aiohttp.ClientError:
                        pass
                    await asyncio.sleep(0.2)
                async with http.ws_connect(target, max_msg_size=64 * 1024 * 1024) as ws:
                    counter = [0]

                    async def cmd(method, **params):
                        counter[0] += 1
                        mid = counter[0]
                        await ws.send_json({"id": mid, "method": method, "params": params})
                        async for msg in ws:
                            data = msg.json()
                            if data.get("id") == mid:
                                return data.get("result", {})

                    await cmd("Page.enable")
                    await cmd("Network.enable")
                    for name, w, h, path, signed, theme in plan:
                        if name == "phone_jobs_public_badge":
                            sess.public_url = "https://quiet-fox-1.trycloudflare.com"
                        await cmd("Network.clearBrowserCookies")
                        await cmd("Emulation.setDeviceMetricsOverride", width=w, height=h,
                                  deviceScaleFactor=1, mobile=w < 600)
                        await cmd("Emulation.setEmulatedMedia",
                                  features=[{"name": "prefers-color-scheme", "value": theme}])
                        url = base + path
                        if signed:
                            url = f"{base}/api/test-login?nonce={nonce}&to=" + path.replace("?", "%3F").replace("=", "%3D").replace("&", "%26")
                        await cmd("Page.navigate", url=url)
                        for _ in range(60):
                            await asyncio.sleep(0.25)
                            if not signed:
                                break
                            got = await cmd("Runtime.evaluate", expression=(
                                "document.getElementById('subtitle') ? document.getElementById('subtitle').textContent : 'x'"))
                            text = got.get("result", {}).get("value", "")
                            if text and text != "Connecting...":
                                break
                        await asyncio.sleep(1.5)
                        shot_data = await cmd("Page.captureScreenshot", format="png")
                        (out_dir / (name + ".png")).write_bytes(base64.b64decode(shot_data["data"]))
                        print(name, "ok", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()

    def run_driver():
        import asyncio as _a
        try:
            _a.run(drive())
        except Exception as exc:  # noqa: BLE001
            done_flag["error"] = repr(exc)
        done_flag["done"] = True

    import asyncio
    worker = threading.Thread(target=run_driver, daemon=True)
    worker.start()
    deadline = time.time() + 240
    while not done_flag and time.time() < deadline:
        app.processEvents()
        time.sleep(0.05)
    if done_flag.get("error"):
        print("ERROR", done_flag["error"])
    sess.public_url = ""

    release.set()
    deadline = time.time() + 30
    while (ctl.running_id() or ctl.waiting()) and time.time() < deadline:
        app.processEvents()
        time.sleep(0.05)
    srv.stop()
    bridge.close()
    ctl.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
