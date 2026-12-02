"use strict";
/* spaCR Run dashboard. Vanilla JS, no build step. Text is always set with
   textContent (never as markup), so nothing from a job can become markup. */
(function () {
  const $ = (id) => document.getElementById(id);
  const S = { me: null, snap: null, sel: "", modules: [], logs: {}, figsFor: "", settingsFor: "",
              last: 0, es: null, fails: 0, poll: null, editing: null, editValues: {}, seen: {} };
  const STATUS = { pending: "Not run", not_run: "Not run", running: "Running", success: "Done",
                   failed: "Failed", skipped: "Skipped" };
  const MAX_LOG = 200000;

  function store(key, value) {
    try { if (value === undefined) { return window.localStorage.getItem(key); }
          window.localStorage.setItem(key, value); } catch (e) { /* storage may be blocked */ }
    return null;
  }

  async function api(method, path, body) {
    const opts = { method, credentials: "same-origin", headers: {} };
    if (method !== "GET") {
      opts.headers["X-CSRF-Token"] = S.me ? S.me.csrf : "";
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body || {});
    }
    let resp;
    try { resp = await fetch(path, opts); } catch (e) { throw new Error("Cannot reach the computer."); }
    if (resp.status === 401) { window.location.replace("/login"); throw new Error("Sign in again."); }
    let data = null;
    try { data = await resp.json(); } catch (e) { data = null; }
    if (!resp.ok) {
      const err = new Error((data && data.error) || ("Request failed (" + resp.status + ")"));
      err.problems = (data && data.problems) || [];
      throw err;
    }
    return data;
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) { node.className = cls; }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }

  function fmtSecs(s) {
    if (s === null || s === undefined) { return ""; }
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? (h + " h " + m + " min") : (m ? (m + " min " + r + " s") : (r + " s"));
  }

  function elapsed(job) {
    if (job.status === "running" && job.started) {
      const t = Date.parse(job.started);
      if (!isNaN(t)) { return fmtSecs((Date.now() - t) / 1000); }
    }
    return fmtSecs(job.elapsed_s);
  }

  /* ------------------------------------------------------------ jobs --- */
  function effectiveStatus(job) { return job.waiting && job.status !== "running" ? "waiting" : job.status; }

  function button(label, cls, fn) {
    const b = el("button", "btn small " + (cls || ""), label);
    b.type = "button";
    b.addEventListener("click", (ev) => { ev.stopPropagation(); fn(b); });
    return b;
  }

  async function act(label, fn) {
    try { await fn(); setNote(""); } catch (e) { setNote(label + ": " + e.message, true); }
  }

  function renderJobs() {
    const snap = S.snap;
    if (!snap) { return; }
    $("machine").textContent = snap.machine || "spaCR Run";
    document.title = (snap.machine || "spaCR") + " - spaCR Run";
    const counts = snap.counts || {};
    const parts = [];
    Object.keys(counts).forEach((k) => parts.push(counts[k] + " " + (STATUS[k] || k).toLowerCase()));
    $("summary").textContent = (snap.paused ? "Paused. " : "") + parts.join(", ");
    $("subtitle").textContent = snap.running_id ? ("Running " + snap.running_id)
      : (snap.paused ? "Paused" : "Idle");
    const pause = $("pause");
    pause.hidden = !(snap.running_id || (snap.waiting || []).length || snap.paused);
    pause.textContent = snap.paused ? "Resume" : "Pause after a safe point";
    const list = $("jobs");
    list.textContent = "";
    $("empty").hidden = snap.jobs.length > 0;
    snap.jobs.forEach((job, index) => list.appendChild(jobCard(job, index, snap.jobs.length)));
    if (!S.sel && snap.jobs.length) { select(snap.running_id || snap.jobs[snap.jobs.length - 1].id, false); }
    updateConsoleHeader();
    store("spacr.lastSnap", JSON.stringify({ at: Date.now(), snap }));
  }

  function jobCard(job, index, total) {
    const st = effectiveStatus(job);
    const li = el("li", "job " + st + (job.id === S.sel ? " sel" : ""));
    const head = el("div", "head");
    head.appendChild(el("span", "name", job.id));
    head.appendChild(el("span", "st", STATUS[st] || (st === "waiting" ? "Waiting" : st)));
    head.addEventListener("click", () => select(job.id, true));
    li.appendChild(head);
    li.appendChild(el("div", "meta",
      [job.module_label || job.module, job.source, elapsed(job)].filter(Boolean).join(" · ")));
    if (job.status === "running" || (job.phase && job.phase.total)) {
      const bar = el("div", "bar"), fill = el("span");
      const p = job.phase || { done: 0, total: 0 };
      fill.style.width = (p.total ? Math.min(100, 100 * p.done / p.total) : 0) + "%";
      bar.appendChild(fill);
      li.appendChild(bar);
      if (p.total) { li.appendChild(el("div", "meta", "Step " + p.done + " of " + p.total)); }
    }
    if (job.error) { li.appendChild(el("div", "err", job.error)); }
    const acts = el("div", "acts");
    if (job.status === "running" || job.waiting) {
      acts.appendChild(button("Stop", "danger", () => {
        if (window.confirm("Stop " + job.id + "?")) { act("Stop", () => api("POST", "/api/jobs/" + job.id + "/stop")); }
      }));
    } else {
      acts.appendChild(button(job.status === "success" ? "Run again" : "Run", "primary",
        () => act("Run", () => api("POST", "/api/jobs/" + job.id + (job.status === "success" ? "/rerun" : "/run")))));
      if (index < total - 1) {
        acts.appendChild(button("Run from here", "", () => act("Run from here",
          () => api("POST", "/api/jobs/" + job.id + "/run-from"))));
      }
    }
    acts.appendChild(button("Settings", "", () => openEditor(job)));
    acts.appendChild(button("Copy", "", () => act("Copy", () => api("POST", "/api/jobs/" + job.id + "/duplicate"))));
    if (job.editable) {
      acts.appendChild(button("↑", "", () => act("Move", () => api("POST", "/api/jobs/" + job.id + "/move", { index: Math.max(0, index - 1) }))));
      acts.appendChild(button("↓", "", () => act("Move", () => api("POST", "/api/jobs/" + job.id + "/move", { index: Math.min(total - 1, index + 1) }))));
      acts.appendChild(button("Remove", "danger", () => {
        if (window.confirm("Remove " + job.id + " from the queue?")) { act("Remove", () => api("DELETE", "/api/jobs/" + job.id)); }
      }));
    }
    li.appendChild(acts);
    return li;
  }

  /* --------------------------------------------------- console / figs --- */
  function select(id, userAction) {
    S.sel = id;
    S.loadedFor = id;
    store("spacr.sel", id);
    renderJobs();
    loadLog(id);
    loadFigures(id);
    loadSettings(id);
    if (userAction && window.matchMedia("(max-width: 999px)").matches) { setTab("console"); }
  }

  function updateConsoleHeader() {
    const job = S.snap && S.snap.jobs.find((j) => j.id === S.sel);
    $("console-title").textContent = job ? ("Console - " + job.id) : "Console";
    const p = job && job.phase;
    $("phase").hidden = !(p && p.total);
    if (p && p.total) {
      $("phase-bar").firstElementChild.style.width = Math.min(100, 100 * p.done / p.total) + "%";
      $("phase-text").textContent = p.text || ("Step " + p.done + " of " + p.total);
    } else { $("phase-text").textContent = ""; }
    $("figures-title").textContent = job ? ("Figures - " + job.id) : "Figures";
  }

  function paintConsole() {
    const pre = $("console");
    const atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = S.logs[S.sel] || "";
    if (atEnd) { pre.scrollTop = pre.scrollHeight; }
  }

  async function loadLog(id) {
    S.logs[id] = S.logs[id] || "";
    paintConsole();
    try {
      const data = await api("GET", "/api/jobs/" + encodeURIComponent(id) + "/log");
      if (data.text) { S.logs[id] = data.text; if (S.sel === id) { paintConsole(); } }
    } catch (e) { /* a job without a log yet */ }
  }

  function onConsole(ev) {
    const text = (S.logs[ev.job] || "") + ev.text;
    S.logs[ev.job] = text.length > MAX_LOG ? text.slice(text.length - MAX_LOG) : text;
    if (ev.job === S.sel) { paintConsole(); }
  }

  function onNotice(ev) {
    const list = $("notices");
    const li = el("li", ev.problem ? "problem" : "", ev.text);
    list.appendChild(li);
    while (list.children.length > 6) { list.removeChild(list.firstChild); }
  }

  async function loadFigures(id) {
    S.figsFor = id;
    const box = $("figures");
    try {
      const figs = await api("GET", "/api/jobs/" + encodeURIComponent(id) + "/figures");
      if (S.figsFor !== id) { return; }
      box.textContent = "";
      $("figures-empty").hidden = figs.length > 0;
      figs.forEach((f) => {
        const a = el("a");
        a.href = "/api/jobs/" + encodeURIComponent(id) + "/figures/" + f.id;
        a.target = "_blank"; a.rel = "noopener";
        if (f.kind.indexOf("image/") === 0) {
          const img = el("img"); img.loading = "lazy"; img.alt = f.name; img.src = a.href; a.appendChild(img);
        } else { a.appendChild(el("div", "meta", "PDF")); }
        a.appendChild(el("span", "", f.name));
        box.appendChild(a);
      });
    } catch (e) { box.textContent = ""; $("figures-empty").hidden = false; }
  }

  const KEY_SETTINGS = ["src", "metadata_type", "nucleus_channel", "cell_channel", "pathogen_channel",
                        "channels", "magnification", "pathogen_model", "cell_diamiter", "nucleus_diameter", "batch_size", "n_jobs"];
  async function loadSettings(id) {
    S.settingsFor = id;
    const box = $("settings");
    try {
      const data = await api("GET", "/api/jobs/" + encodeURIComponent(id) + "/settings");
      if (S.settingsFor !== id) { return; }
      box.textContent = "";
      const keys = Object.keys(data.values);
      const shown = keys.filter((k) => KEY_SETTINGS.indexOf(k) >= 0);
      (shown.length ? shown : keys.slice(0, 12)).forEach((k) => {
        box.appendChild(el("dt", "", k));
        box.appendChild(el("dd", "", fmtVal(data.values[k])));
      });
    } catch (e) { box.textContent = ""; }
  }

  function fmtVal(v) { return (v !== null && typeof v === "object") ? JSON.stringify(v) : String(v); }

  /* ------------------------------------------------------- settings --- */
  async function openEditor(job) {
    const dlg = $("editor");
    S.editing = job; S.editValues = {};
    $("editor-title").textContent = "Settings - " + job.id;
    $("editor-msg").textContent = "";
    $("editor-note").textContent = job.editable
      ? "Change a value, then Save, or run the job again with the new values."
      : "This job is running or finished, so it cannot be changed. Run again makes a copy with your changes.";
    $("editor-save").hidden = !job.editable;
    const box = $("editor-fields");
    box.textContent = "Loading...";
    if (typeof dlg.showModal === "function") { dlg.showModal(); } else { dlg.setAttribute("open", ""); }
    try {
      const data = await api("GET", "/api/jobs/" + encodeURIComponent(job.id) + "/settings");
      box.textContent = "";
      Object.keys(data.values).forEach((k) => {
        const id = "f_" + k;
        const lab = el("label", "", k); lab.htmlFor = id;
        const inp = el("input"); inp.type = "text"; inp.id = id; inp.value = fmtVal(data.values[k]);
        inp.autocomplete = "off"; inp.spellcheck = false;
        inp.addEventListener("input", () => { S.editValues[k] = inp.value; });
        box.appendChild(lab); box.appendChild(inp);
      });
    } catch (e) { box.textContent = ""; $("editor-msg").textContent = e.message; }
  }

  function showProblems(e) {
    const lines = (e.problems || []).filter((p) => p.severity === "error")
      .map((p) => (p.setting ? p.setting + ": " : "") + p.message);
    $("editor-msg").textContent = lines.length ? lines.join("\n") : e.message;
  }

  async function saveEdits(id) {
    if (Object.keys(S.editValues).length) {
      await api("POST", "/api/jobs/" + id + "/settings", { values: S.editValues });
      S.editValues = {};
    }
  }

  function wireEditor() {
    $("editor-close").addEventListener("click", () => $("editor").close());
    $("editor-save").addEventListener("click", async () => {
      try { await saveEdits(S.editing.id); $("editor").close(); loadSettings(S.editing.id); }
      catch (e) { showProblems(e); }
    });
    $("editor-rerun").addEventListener("click", async () => {
      const job = S.editing;
      try {
        let id = job.id;
        if (!job.editable) { id = (await api("POST", "/api/jobs/" + job.id + "/duplicate")).id; }
        await saveEdits(id);
        await api("POST", "/api/jobs/" + id + "/run");
        $("editor").close();
      } catch (e) { showProblems(e); }
    });
  }

  /* ----------------------------------------------------------- misc --- */
  function setNote(text, problem) {
    const msg = $("add-msg");
    msg.textContent = text;
    if (text) { onNotice({ text, problem: !!problem }); }
  }

  function setTab(tab) {
    document.body.setAttribute("data-tab", tab);
    Array.prototype.forEach.call(document.querySelectorAll("#tabs button"),
      (b) => b.classList.toggle("on", b.getAttribute("data-tab") === tab));
    store("spacr.tab", tab);
  }

  function setConn(on) {
    const dot = $("conn");
    dot.className = "dot " + (on ? "on" : "off");
    $("offline").hidden = on;
    if (!on) {
      const cached = JSON.parse(store("spacr.lastSnap") || "null");
      const when = cached ? new Date(cached.at).toLocaleTimeString() : "never";
      $("offline").textContent = "Not connected to " + ((S.snap && S.snap.machine) || "the computer") + "; last seen " + when + ".";
    }
  }

  function onState(data) {
    S.snap = data; S.last = data.seq || S.last;
    renderJobs();
    const job = S.sel ? data.jobs.find((j) => j.id === S.sel) : null;
    if (job && S.loadedFor !== job.id) { select(job.id, false); }
    if (job) {
      if (S.seen[job.id] !== undefined && S.seen[job.id] !== job.status && job.status !== "running") {
        loadFigures(job.id); loadSettings(job.id);
      }
      S.seen[job.id] = job.status;
    }
  }

  function connect() {
    if (S.es) { S.es.close(); }
    const es = new EventSource("/api/events");
    S.es = es;
    es.onopen = () => { S.fails = 0; setConn(true); stopPolling(); };
    es.addEventListener("state", (m) => onState(JSON.parse(m.data)));
    es.addEventListener("console", (m) => onConsole(JSON.parse(m.data)));
    es.addEventListener("notice", (m) => onNotice(JSON.parse(m.data)));
    es.onerror = () => {
      setConn(false); S.fails += 1;
      if (S.fails >= 3) { es.close(); startPolling(); }
    };
  }

  function startPolling() {
    if (S.poll) { return; }
    S.poll = window.setInterval(async () => {
      try {
        const data = await api("GET", "/api/state?since=" + S.last);
        (data.events || []).forEach((e) => {
          if (e.kind === "console") { onConsole(e.data); } else if (e.kind === "notice") { onNotice(e.data); }
        });
        S.last = data.seq; onState(data); setConn(true);
      } catch (e) { setConn(false); }
    }, 3000);
  }
  function stopPolling() { if (S.poll) { window.clearInterval(S.poll); S.poll = null; } }

  async function boot() {
    S.me = await api("GET", "/api/me");
    const badge = $("badge");
    badge.hidden = false;
    badge.className = "badge " + (S.me.public_url ? "public" : "local");
    badge.textContent = S.me.public_url ? "PUBLIC" : "LOCAL";
    $("machine").textContent = S.me.machine;
    const params = new URLSearchParams(window.location.search);
    setTab(params.get("tab") || store("spacr.tab") || "jobs");
    S.sel = params.get("job") || "";
    try {
      S.modules = await api("GET", "/api/modules");
      const sel = $("module");
      S.modules.forEach((m) => { const o = el("option", "", m.label); o.value = m.key; sel.appendChild(o); });
    } catch (e) { /* the list stays empty */ }
    onState(await api("GET", "/api/state"));
    connect();
    window.setInterval(() => { if (S.snap) { renderJobs(); } }, 5000);
    if ("serviceWorker" in navigator && window.isSecureContext) {
      navigator.serviceWorker.register("/sw.js").catch(() => { /* untrusted certificate: no offline shell */ });
    }
  }

  function wire() {
    Array.prototype.forEach.call(document.querySelectorAll("#tabs button"),
      (b) => b.addEventListener("click", () => setTab(b.getAttribute("data-tab"))));
    $("pause").addEventListener("click", () => act("Pause",
      () => api("POST", S.snap && S.snap.paused ? "/api/queue/resume" : "/api/queue/pause")));
    $("add").addEventListener("click", async () => {
      const folder = $("folder").value.trim();
      if (!folder) { setNote("Give the folder to analyse.", true); return; }
      try {
        const r = await api("POST", "/api/jobs", { module: $("module").value, folder });
        setNote("Added " + r.id + "."); $("folder").value = "";
      } catch (e) { setNote(e.message, true); }
    });
    $("menu-btn").addEventListener("click", () => { $("menu").hidden = !$("menu").hidden; });
    $("signout").addEventListener("click", async () => {
      try { await api("POST", "/api/logout"); } catch (e) { /* redirect handles it */ }
      window.location.replace("/login");
    });
    $("signout-all").addEventListener("click", async () => {
      if (!window.confirm("Sign out every phone and computer?")) { return; }
      try { await api("POST", "/api/logout-all"); } catch (e) { /* redirect handles it */ }
      window.location.replace("/login");
    });
    window.addEventListener("offline", () => setConn(false));
    wireEditor();
  }

  wire();
  boot().catch((e) => { $("subtitle").textContent = e.message; setConn(false); });
})();
