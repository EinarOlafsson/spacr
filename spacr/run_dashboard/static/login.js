"use strict";
(function () {
  const form = document.getElementById("login-form");
  const msg = document.getElementById("login-msg");
  const btn = document.getElementById("login-btn");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    msg.textContent = "";
    btn.disabled = true;
    try {
      const resp = await fetch("/api/login", {
        method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("username").value.trim(),
          password: document.getElementById("password").value }) });
      if (resp.ok) { window.location.replace("/"); return; }
      let text = "Could not sign in.";
      try { text = (await resp.json()).error || text; } catch (e) { /* keep text */ }
      msg.textContent = text;
    } catch (e) {
      msg.textContent = "Cannot reach the computer.";
    } finally {
      btn.disabled = false;
    }
  });
})();
